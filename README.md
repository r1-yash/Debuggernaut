# Debuggernaut

Debuggernaut is an autonomous Python bug-fixing agent. Given a GitHub repository and an issue, it explores the code, proposes a fix, verifies it with the project's tests, and can open a pull request.

## How it works

1. Fetch the issue title and body from GitHub.
2. Explore the repository with read, list-directory, and code-search tools. Long files can be read by line range.
3. Propose targeted edits to one existing file. Each edit replaces a piece of text that must match exactly once. The file is written only if every edit is valid and, for Python files, the result parses.
4. Apply the fix and run the configured test command.
5. If the tests fail, revert the change, diagnose the attempt as `wrong_file` or `wrong_fix`, and retry. The default limit is three attempts.
6. Keep a passing fix and optionally open a pull request.

The loop is implemented with LangGraph in `src/swe_agent/agent/loop.py`.

## Usage

### Setup

Requires Python 3.13+, `git`, and `uv`. `uv` is required for benchmark runs because each target repository gets its own environment.

```bash
uv sync
```

Both `main.py` and `streamlit_app.py` load a `.env` file automatically. Set the credentials you need:

```dotenv
# Qwen via OpenRouter
QWEN_API_KEY=...
# Token Harbor
TOKENHARBOR_API_KEY=...
TOKENHARBOR_MAX_INPUT_TOKENS=60000
# Optional for issue fetching; required to open a pull request
GITHUB_TOKEN=...
```

Set `LLM_PROVIDER=qwen` or `LLM_PROVIDER=tokenharbor`, or pass `--provider` on the command line. `--model` and `--base-url` override the defaults. Token Harbor also requires `--max-input-tokens` or `TOKENHARBOR_MAX_INPUT_TOKENS`.

The Streamlit UI uses the model client constructed in `streamlit_app.py`, not the CLI provider flags. Configure that client's API key in `.env` as well.

### Streamlit UI

```bash
uv run streamlit run streamlit_app.py
```

1. Enter a repository URL and click **Fetch Issues**. The app fetches up to 10 recent open issues.
2. Select an issue, enter a shell-style test command such as `python -m pytest test_calc.py`, and optionally enable **Open a pull request if the fix succeeds**.
3. Click **Run Agent**. The app shallow-clones the repository's default branch and runs the resolution loop.
4. Each attempt appears in an expander with the changed file, reasoning, test stdout, and test stderr. A successful fix shows the success message and, if requested, a link to the new pull request.

The UI runs in the host environment. It does not use the benchmark's isolated environments, baseline gate, or run reports.

### CLI

`main.py` is the benchmark and validation CLI. `--config` is required.

```bash
uv run main.py --config benchmark/repos.json --validate
uv run main.py --config benchmark/repos.json --provider tokenharbor --max-input-tokens 60000
```

A config maps `owner/repository` to an issue number, the full 40-character commit before the fix, a test command, and an optional `test_patch`.

- `--validate` checks that each entry's tests fail on the pinned commit. It makes no LLM calls and needs no API key.
- A normal run sets up each environment, applies the test patch, requires the baseline to fail, runs the agent, and writes reports under `runs/`.
- `--limit N` and `--results-file PATH` apply only with `--validate`.
- `--retry-errored` retries infrastructure failures on resume.
- `--max-retries`, `--max-retry-after`, and `--max-input-tokens` control provider retries and request limits.
- `--install-timeout`, `--test-timeout`, and `--setup-deadline` bound setup and test execution.
- `--open-pr` is rejected in benchmark mode. Pull requests are created through the Streamlit UI.

## Results on a toy repo

> These results come from the previous version of the agent, which rewrote whole files.

[`r1-yash/toy-bug-repo`](https://github.com/r1-yash/toy-bug-repo) contains four isolated single-file bugs, each with a pytest file and a GitHub issue. The agent resolved all 4/4 issues, and all four pull requests have been merged.

| Issue | Outcome | File changed | Proposed solution |
| --- | --- | --- | --- |
| #1 Senior discount not applied at exactly 65 | Resolved ([PR #5](https://github.com/r1-yash/toy-bug-repo/pull/5), merged) | `calc.py` | Changed `age > 65` to `age >= 65` so customers aged exactly 65 receive the senior discount. |
| #2 Multiline parser drops the final line | Resolved ([PR #7](https://github.com/r1-yash/toy-bug-repo/pull/7), merged) | `parser.py` | Removed the off-by-one iteration bug by processing every line returned by `splitlines()`, while retaining whitespace cleanup and empty-line filtering. |
| #3 `TypeError` when validating `None` | Resolved ([PR #8](https://github.com/r1-yash/toy-bug-repo/pull/8), merged) | `validator.py` | Added explicit input validation: `None` raises `ValueError`, non-string values raise `TypeError`, and valid strings are checked for length and alphanumeric characters. |
| #4 Reorder check uses the wrong threshold | Resolved ([PR #6](https://github.com/r1-yash/toy-bug-repo/pull/6), merged) | `inventory.py` | Corrected the condition from `stock_level > threshold` to `stock_level <= threshold`, triggering reordering when stock reaches or falls below the threshold. |

## Benchmark

> All benchmark results below come from the previous version of the agent, which rewrote whole files.
>
> The current targeted-edit version passes the test suite, and its live benchmark has not been run yet.

The benchmark is a separate evaluation harness in `benchmark/`, driven by the `--config` flow. It is not the Streamlit UI workflow. Each candidate is pinned to the commit before the fix, its test patch is applied before the agent runs, and the baseline tests must fail before the agent starts. The agent can read the test patch but cannot modify it. A candidate is resolved only when the configured benchmark tests pass, not when the entire repository test suite passes; this is not hidden-test evaluation. The reported runs used a free DeepSeek model via Token Harbor.

The Streamlit UI is the interactive workflow: it clones a repository's default branch, lets you select an open issue and a test command, runs one issue at a time, and can open a pull request. It does not use the benchmark's pinned commits, isolated environments, baseline gate, or run reports.

### Dataset and candidate selection

The candidates were sourced from [SWE-bench-Extra](https://huggingface.co/datasets/nebius/SWE-bench-extra), the `nebius/SWE-bench-extra` dataset hosted by Nebius on Hugging Face.

`benchmark/tools/build_candidates.py` reads a pinned dataset revision and screens rows for Debuggernaut's Python-focused scope. It requires a Python test patch, exactly one modified Python source file (excluding test, documentation, and CI paths), a fix file that exists at the pinned base commit, and a pytest command derived from the test patch. It also requires a real GitHub issue closed by the corresponding fix PR, with a matching title, and excludes repositories with heavy or system-level test dependencies.

The selected entries in `benchmark/final_ids.txt` and `benchmark/repos.json` pin the pre-fix commits and apply the chosen test patches so each failure is reproduced before the agent runs.

Thirteen candidates were configured and selected. Twelve were evaluated. One configured candidate was omitted before evaluation because its repository contained C code and dependencies, which was not that big of an issue. But the issue was having the context too large which was hitting the rate limit for free tier of tokenHarbor api ; it is not counted as a failure.

Of the 12 attempted candidates, 6 succeeded, 5 failed for agent-related reasons, and 1 could not be installed because an infrastructure dependency download failed. The agent benchmark result is **6/11 resolved (54.5%)**, excluding the infrastructure failure from the agent success-rate denominator. Counting every attempted candidate gives **6/12 (50%)**; the extra non-pass in that denominator is the infrastructure failure.

These results are test outcomes, not pull requests. The successful benchmark run records contain no PR URLs, and all six successful fixes passed the configured benchmark tests.

### Successful candidates

| Issue | Outcome | File changed | Proposed solution |
| --- | --- | --- | --- |
| `pyupgrade#936` | Resolved | `pyupgrade/_plugins/shlex_join.py` | Restricted the `shlex.join()` rewrite to joins using exactly a single-space separator, preventing incorrect rewrites for other separators. |
| `dynamic-yaml#28` | Resolved | `dynamic_yaml/__init__.py` | Defaulted `sort_keys` to `False` using `kwargs.setdefault`, preserving insertion order while retaining explicit sorting support. |
| `pymdown-extensions#2243` | Resolved | `pymdownx/keys.py` | Added link-context detection to prevent keyboard shortcut processing from modifying link and image URLs, including base64 data URIs. |
| `pre-commit-hooks#1038` | Resolved | `pre_commit_hooks/pretty_format_json.py` | Changed an early `return 1` to `continue` so processing continues for subsequent files while preserving the non-zero failure status. |
| `pyrsistent#280` | Resolved | `pyrsistent/_helpers.py` | Replaced an exact `dict` type check with `isinstance(o, dict)` so dictionary subclasses are recursively frozen. |
| `towncrier#584` | Resolved | `src/towncrier/_builder.py` | Added a digit-only guard before integer conversion to avoid incorrectly interpreting non-numeric fragments as integer strings. |

### Run metrics

| Issue | Attempts | LLM calls | Input tokens | Output tokens | Total tokens |
|---|---:|---:|---:|---:|---:|
| `pyupgrade#936` | 1 | 6 | 41,008 | 5,744 | 46,752 |
| `dynamic-yaml#28` | 1 | 11 | 89,059 | 5,197 | 94,256 |
| `pymdown-extensions#2243` | 1 | 11 | 100,808 | 11,994 | 112,802 |
| `pre-commit-hooks#1038` | 1 | 9 | 77,320 | 3,484 | 80,804 |
| `pyrsistent#280` | 1 | 9 | 85,504 | 4,925 | 90,429 |
| `towncrier#584` | 1 | 11 | 130,947 | 13,581 | 144,528 |
| **Total** | **6** | **57** | **524,646** | **44,925** | **569,571** |

These metrics cover only the six successful runs, not the total cost of the full benchmark.

### Unsuccessful candidates

| Issue | Outcome | Reason |
| --- | --- | --- |
| `sqlparse#763` | Agent failure | Invalid proposal/schema responses; required proposal fields were missing. |
| `mashumaro#184` | Agent failure | Localized code fragments were treated as full-file replacements, corrupting the target module. |
| `shtab#165` | Agent failure | Malformed generated source and partial-file replacement caused syntax/import failures. |
| `scitokens#192` | Agent failure | Repeated invalid proposal/schema responses; required fields were missing. |
| `pyserde#435` | Agent failure | Malformed proposal output and incomplete full-file replacement caused syntax/name errors. |
| `fixup_shaper_svg#2` | Infrastructure failure | Dependency installation failed because fetching pytest from PyPI timed out; this is not an agent reasoning failure. |

### Combined results (previous version)

| Evaluation | Resolved |
| --- | --- |
| Toy repository | 4/4 |
| Real-world benchmark, agent denominator | 6/11 |
| Real-world benchmark, all attempted | 6/12 |
| Combined, toy plus all attempted benchmark candidates | 10/16 (62.5%) |

The 10/16 figure combines the 4 toy-repo issues with all 12 attempted benchmark candidates, including the infrastructure failure. It aggregates two different evaluation sets and is not a single benchmark score.

### Run records and statuses

Each entry writes a JSON record to `runs/` as `<timestamp>_<owner>-<repository>_<issue>.json`. A record contains the repository, issue, commit, provider, model, status, failure class, reason, and error text, timing, attempt and LLM-call counts, token usage, applied test-patch paths, baseline and environment summaries, per-attempt details, and any PR URL. A run also writes `<timestamp>_benchmark_summary.json` with counts by status and the paths of the included reports.

On resume, an entry is skipped when `runs/` has a record with the same repository, issue, commit, provider, model, and base-URL host and a status from the table below. `--retry-errored` makes `errored`, `could_not_install`, and `provider_unavailable` eligible to run again.

| Status | Meaning |
| --- | --- |
| `success` | The fix passed the configured tests. |
| `failed` | The agent did not produce a passing fix. |
| `test_timeout` | An agent test command timed out. |
| `context_too_large` | A request exceeded the configured input limit. |
| `could_not_install` | The entry's environment could not be installed. |
| `provider_unavailable` | The provider rejected a required feature or stayed unavailable. |
| `errored` | Clone, checkout, baseline, or another setup step failed. |

## Project layout

```text
main.py                    Benchmark and validation CLI
streamlit_app.py           Streamlit UI
pyproject.toml             Project metadata and dependencies
src/swe_agent/
  llm.py                   Provider clients, retries, and usage accounting
  agent/
    loop.py                Propose, test, diagnose, and retry loop
    fixer.py               Exploration tools and fix proposal
    edits.py               Match and apply targeted edits in memory
    structured.py          Parse and validate structured model replies
    diagnose.py            Classify failed attempts
    executor.py            Apply, test, and revert fixes
    guardrails.py          Test-file and proposal guardrails
    pr.py                  Fork, commit, push, and PR creation
  ingestion/
    clone.py               Repository cloning
    issues.py              GitHub issue fetching
  benchmark/
    config.py              Config loading and validation
    environment.py         Isolated per-entry environments
    baseline.py            Baseline failure classification
    test_patch.py          Test patch application
    validate.py            Zero-LLM reproduction checks
    runner.py              Entry lifecycle, resume, and statuses
    reporting.py           Run records, failure labels, and summaries
benchmark/
  repos.json               Committed benchmark config
  final_ids.txt            Selected benchmark entries
  patches/                 Test patches used by the config
  results/                 Saved validation results
  tools/                   Candidate builder, version comparison, and tooling
docs/
  edit-redesign.md         Design of the targeted-edit approach
run_logs/                  Logs and records from the previous version's runs
tests/                     Test suite
```
