# Debuggernaut

Debuggernaut is an autonomous Python bug-fixing agent. Given a GitHub repository and an issue, it explores the code, proposes a fix, verifies it with the project's tests, and can open a pull request.

## How it works

1. Fetch the issue title and body from GitHub.
2. Explore the repository with read, list-directory, and code-search tools.
3. Propose a schema-validated full rewrite of one existing file.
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

[`r1-yash/toy-bug-repo`](https://github.com/r1-yash/toy-bug-repo) contains four isolated single-file bugs, each with a pytest file and a GitHub issue. The agent solved 4/4 issues.

| Issue | File | Pull request |
| --- | --- | --- |
| #1 Senior discount not applied at exactly 65 | `calc.py` | [#5](https://github.com/r1-yash/toy-bug-repo/pull/5), merged |
| #2 Multiline parser drops the final line | `parser.py` | [#7](https://github.com/r1-yash/toy-bug-repo/pull/7), open |
| #3 `TypeError` when validating `None` | `validator.py` | [#8](https://github.com/r1-yash/toy-bug-repo/pull/8), open |
| #4 Reorder check uses the wrong threshold | `inventory.py` | [#6](https://github.com/r1-yash/toy-bug-repo/pull/6), merged |

Two pull requests are merged and two are open and unmerged because the author has not merged them yet. The open pull requests are not failures.

## Benchmark (work in progress)

The benchmark is a separate offline evaluation harness in `benchmark/`, driven by the `--config` flow; it is not how the app is normally used. It configures 13 real GitHub issues, each with a held-out failing test patch that is applied before the run and must fail first. A fix counts only if the tests then pass. The model is a free DeepSeek model via Token Harbor.

The benchmark is incomplete. The numbers below cover only the first 5 entries run, up to and including `mashumaro#184`: **3/5 resolved**.

| Issue | Outcome | Reason |
| --- | --- | --- |
| `pyupgrade#936` | Resolved | The fix passed the held-out tests. |
| `dynamic-yaml#28` | Resolved | The fix passed the held-out tests. |
| `pymdown-extensions#2243` | Resolved | The fix passed the held-out tests. |
| `sqlparse#763` | Not resolved | The model returned an empty or null fix for a 961-line rewrite. |
| `mashumaro#184` | Not resolved | Fix generation was blocked because the input-size estimate exceeded the 120K limit; the estimator over-counted real usage by roughly 1.6x to 2.6x. |

fixup_shaper_svg#2 and shtab#165 were also attempted afterwards and not resolved; the remaining 6 entries have not been run yet.

- The first full run (0 of 13) happened before the exploration-loop fixes.
- The token estimator over-counted and was replaced by a more accurate tokenizer afterwards; results were not rerun.
- `sqlparse#763` and `mashumaro#184` were rerun after harness fixes, and the table shows the latest outcome.
- The remaining entries are not failures, just not run yet. This section will be updated when the benchmark completes.

## Limitations

- Python repositories only. The agent produces a full-file rewrite, not a partial patch.
- One issue is processed at a time; runs are not parallelized.
- The Streamlit UI does not provide benchmark isolation, baseline validation, or run reports.
- Tests are visible to the agent and protected from modification. This is not hidden-test evaluation.
- Opening pull requests requires a `GITHUB_TOKEN` with permission to fork the repository and create a pull request.

## Project layout

```text
main.py                 Benchmark and validation CLI
streamlit_app.py        Streamlit UI
benchmark/              Benchmark config, test patches, and tooling
src/swe_agent/
  agent/                Exploration, fixes, execution, diagnosis, PRs
  ingestion/            Cloning and GitHub issue fetching
  benchmark/            Environments, baseline checks, runner, reports
tests/                  Test suite
```
