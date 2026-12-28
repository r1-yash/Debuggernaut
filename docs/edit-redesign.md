# Targeted edits instead of whole-file rewrites

## The problem

On 11 real GitHub issues the agent solved 6 and failed 5. The records in
`run_logs/runs/` show two causes, which can overlap.

### Cause 1: the agent had to rewrite code it never saw

- `read_file` cut every file at 24,000 characters (with a 120,000-token input
  limit), and there was no way to ask for the rest.
- The reply had to contain `new_content`, the complete new file, and
  `apply_fix` replaced the file with it.

For a longer file this cannot work. The model either invents the missing part
or returns only the part it changed, and that fragment then replaces the whole
module.

| Issue | File size | What was written back | Result |
| --- | ---: | --- | --- |
| mashumaro#184 | 45,518 | 5,171, 5,224 and 932 characters | `IndentationError`, three times |
| shtab#165 | 31,206 | 130, 131 and 24,093 characters | `SyntaxError`, then `ImportError` twice |
| pyserde#435 | 30,369 | 1,731, 2,246 and 2,272 characters | `SyntaxError` twice, then `NameError` |

The model often knew this. In shtab attempt 2, mashumaro attempt 3 and pyserde
attempt 3 it wrote that its answer was only the changed region and had to be
put in place inside the file.

All six successes were in files of 1,766 to 10,849 characters.

### Cause 2: JSON mode told the model to answer with the wrong thing

scitokens#192 answered `{"type": "json_object"}` three times.

Fix requests were sent with `response_format={"type": "json_object"}`. The
official DeepSeek V4.1 prompt template turns that setting into this text in the
system prompt:

```text
## Response Format:

You MUST strictly adhere to the following schema to reply:
{"type": "json_object"}
```

The model followed it literally. Each retry then showed the model its own wrong
answer twice, which made the same answer more likely.

Evidence that this text really reached the model: the local token counter
renders the same template, and its count, including those 22 extra tokens,
equals the count reported by the provider in 25 of the 26 recorded JSON-mode
calls. The other call differs by exactly 22.

This explains the exact text of the reply. It does not prove that JSON mode
alone caused the failure:

- The six successful fixes and all six diagnoses also used JSON mode, and their
  replies were fine.
- The file to fix, `src/scitokens/scitokens.py`, has 26,088 characters, so it
  was over the read limit too. All five failures involve such a file.

The model may have fallen back on the misleading text because it could not
produce the whole file. Separating the two needs live runs. The new design
removes both.

sqlparse#763 returned only `file_path` three times. The same misleading
instruction was present, and so was the whole-file requirement on a file of
29,422 characters. The records cannot separate the two.

### A smaller cause: escaped source

Tool results were JSON-encoded before the model saw them, so `\W` appeared as
`\\W` and every quote had a backslash. That is a poor source to copy exact text
from.

## The design

### Reading

- `repository_read_file` takes optional `start_line` and `end_line`.
- Lines are shown as `L12|code`. The first line of output gives the range, the
  total line count, and the exact range to request next if output was cut.
- Output is cut between lines, never inside one, unless a single line is larger
  than the whole limit.
- Source is sent to the model without JSON escaping.
- The tool schema is generated from the function signature for all three
  providers, so Gemini, Qwen and Token Harbor all offer the new arguments.

Line numbers cannot reach a file. An `old_text` with a prefix does not match,
and the model is told why. A `new_text` with a prefix is rejected.

**The size limit.** The 2-characters-per-token estimate was checked with the
real tokenizer on 11 benchmark files. Raw source has 3.1 to 4.5 characters per
token. With line numbers and JSON escaping, the lowest value was 2.4. Two is a
safe floor, so the limit stays at 24,000 characters. A larger limit would only
fill the context faster, now that the rest of a file is reachable.

### Editing

The reply is now `file_path`, `edits` and `reasoning`. Each edit has `old_text`
and `new_text`.

1. The path and protected-test checks run first, as before.
2. Every `old_text` must occur exactly once in the original file.
3. Edits are matched against the original file, not against each other's
   results, and must not overlap. Their order does not matter.
4. All edits are applied in memory. One bad edit rejects all of them.
5. For Python files the result must pass `ast.parse`. A new invalid escape such
   as `"\W"` is also rejected, because it broke shtab attempt 1.
6. Only then is a `FixResult` created and the file written.

`FixResult` still has `original_content` and `new_content`, so reverting,
diffs, reports and pull requests work as before. The file's own line endings
are kept. If the test step itself fails to run, the edit is reverted.

There is no fallback to whole-file replacement.

### Repairs

| Problem | Budget | Uses a test attempt? |
| --- | --- | --- |
| Reply is not a proposal, or was cut off | 2 retries | No |
| Edits do not match, change nothing, or break the syntax | 3 repairs | No |
| Edits still unusable after those repairs | 1 fresh exploration | No |
| Tests fail | 3 attempts | Yes |

The model has no tools during a repair, so the message includes what it needs:
the closest real text for zero matches, the line numbers and surrounding code
for several matches, or the broken lines for a syntax error. Each message ends
with the format rules and a short invented example.

### Bad replies

- Fix requests to DeepSeek V4.1 Flash no longer use JSON mode. The real schema
  is sent in the prompt, and code fences around the JSON are accepted.
- Diagnosis requests keep JSON mode, because their replies did not show the
  problem.
- A reply stopped by the output limit is recognised from the provider's
  `finish_reason`, or from JSON that ends halfway, and is reported as cut off.
- Unusable replies are described to the model but not repeated back to it. A
  proposal whose edits were rejected is shown in full, so it can be corrected.

### Failure labels

Each run record has `failure_label`: `bad_reply`, `edit_did_not_match`,
`syntax_error`, `output_cut_off`, `wrong_file`, `wrong_fix`,
`context_too_large` or `infrastructure`.

`failure_label_basis` says what the label rests on. This matters because the
last attempt is never diagnosed: its label comes from an earlier diagnosis of
the same file, or defaults to `wrong_fix` with the basis `tests_failed`.

`status`, `failure_class` and the record's schema version are unchanged.

## Alternatives that were rejected

- **Only raise the read limit.** The model would still have to reproduce
  45,000 characters without a mistake. shtab attempt 3 hit the 32,000-token
  output limit twice while trying.
- **Unified diffs.** Models often get line counts and context lines wrong, and
  a tool that applies such a diff loosely can change the wrong place.
- **Edits by line number.** Short, but a number that is off by one silently
  changes the wrong line. Exact text fails loudly.
- **Loose matching that ignores whitespace.** In Python, indentation is
  meaning. A near match is shown to the model but never applied.
- **Applying edits one after another.** An earlier edit could create or remove
  a match for a later one.
- **`json_schema` response format.** The template would show the real schema,
  but it was never tried with this provider. Plain text requests are known to
  work there.

## Risks

- **More context use.** Long files can now be read in full, so a run can reach
  the input limit sooner. The per-read limit and the token check are unchanged,
  and such runs are labelled `context_too_large`.
- **More model calls.** A run can now spend extra calls on repairs. The budgets
  above limit them.
- **Without JSON mode, replies may contain extra text.** The parser takes the
  last complete object that fits the schema.
- **The syntax check uses the agent's Python version.** Syntax that is newer
  than the target project's Python is caught by the tests, not by the check.
- **A file that is already invalid Python** can only be edited if the edit
  makes it valid.
- **One file per fix.** This limit existed before and has not changed.

## Measuring the change

`benchmark/tools/compare_versions.py` runs an old and a new checkout on the same
issues with the same model and settings, and reports every run. It refuses
to resume when the code, settings, or benchmark files have changed, and counts
solved issues out of all configured ones.

No live comparison has been run yet. Only the edit path has been checked: the
localized changes recorded in shtab attempt 2, mashumaro attempt 3 and pyserde
attempt 3 were converted by hand to `edits` and sent through the full harness by
a local stand-in for the model. All three passed their benchmark tests. This
shows that the old reply format broke those changes. It does not show how often
the agent now solves these issues.
