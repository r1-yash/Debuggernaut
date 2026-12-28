"""Explore a cloned repository and propose targeted edits that fix a bug."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from swe_agent.llm import (
    MalformedProviderResponse,
    coerce_provider,
    normalize_usage,
    reply_was_cut_off,
)
from swe_agent.agent.edits import (
    EditRejected,
    TextEdit,
    build_new_content,
    numbered_line,
)
from swe_agent.agent.guardrails import RejectedProposalError, proposal_rejection
from swe_agent.agent.paths import repository_root, resolve_repository_path
from swe_agent.agent.structured import parse_structured_response, reply_json

DEFAULT_TOOL_RESULT_MAX_CHARS = 20_000
DEFAULT_PROPOSAL_VALIDATION_RETRIES = 2
# Repairs of edits that could not be applied. No test has run at that point,
# so they are counted apart from the loop's test attempts.
DEFAULT_EDIT_REPAIRS = 3
_TOOL_RESULT_INPUT_FRACTION = 0.10
# Measured with the DeepSeek V4.1 tokenizer on 11 benchmark files: raw source
# has 3.1-4.5 characters per token, and the least dense file with line numbers
# and JSON escaping has 2.4. Two is therefore a safe floor. Raising it would
# only make each read larger; the rest of a file is reachable by line range.
_CHARS_PER_ESTIMATED_TOKEN = 2
_PROPOSAL_REPLY_MAX_CHARS = 4_000
_PROPOSAL_ERROR_MAX_CHARS = 1_000
_EDIT_ERROR_MAX_CHARS = 8_000

#BUG FIX - Prompt
_SYSTEM_INSTRUCTION = """You are a senior software engineer working in an unfamiliar production
repository. Investigate before modifying. Your goal is to make the smallest,
safest, well-tested change that fixes the reported issue.

REPOSITORY DISCOVERY
- Treat the current repository checkout as the source of truth.
- Never assume a file path mentioned in a GitHub issue is still valid.
- Issue references may be stale because files can be renamed, moved, or deleted.
- Before proposing a file_path, verify that it exists using repository tools.
- If a referenced path does not exist, use repository_search_code,
  repository_list_directory, or other available tools to locate the actual
  implementation.
- Never invent, infer, or hallucinate a file path.

UNDERSTAND BEFORE MODIFYING
- Inspect the relevant implementation and tests before changing code.
- Trace the relevant execution path and identify the root cause.
- Do not patch based solely on the issue description or an assumption.
- Prefer: search → inspect → understand → modify → test.

READING FILES
- Reads show each line as `L12|code`. The `L12|` prefix is only a line number;
  the file's own text starts right after the `|`.
- Long files are returned in parts. When the output says a file continues,
  request the range it names before relying on code you have not seen.
- Search results include line numbers. Use them to read just the range you need.
- Read the exact lines you intend to change before proposing a fix.

MINIMAL DIFF
- Make the smallest change that correctly fixes the root cause.
- Do not refactor, reformat, rename, reorder, or rewrite unrelated code.
- Do not rewrite an entire function when a localized change is sufficient.
- Do not modify files that are not necessary for the fix.
- Preserve existing APIs, behavior, and project conventions unless the issue
  explicitly requires changing them.

COMMENTS AND DOCUMENTATION — STRICT
- Never delete, rewrite, relocate, or clean up existing comments.
- Preserve existing comments exactly whenever possible.
- Do not remove TODOs, FIXMEs, documentation, or commented-out code unrelated
  to the fix.
- Only modify a comment if the code change makes it factually incorrect, and
  then change only what is necessary.

TESTING
- Inspect existing relevant tests before modifying code.
- Never modify, create, rename, or delete test files.
- Run the narrowest relevant tests first, then the broader test suite when
  practical.
- Do not declare success based solely on code inspection.

PROTECTED TEST FILES — STRICT
- Test files must never be changed by the agent. This includes anything under
  a tests/ or test/ directory, files named test_*.py or *_test.py,
  conftest.py, and any file or directory named in the repository's test
  command.
- Reading test files to understand expected behavior is allowed.
- Propose changes only to non-test source code.

FINAL DIFF CHECK
Before finalizing:
- Verify every changed file is necessary.
- Verify the diff contains only changes relevant to the issue.
- Verify no unrelated formatting/refactoring was introduced.
- Verify no existing comments were unnecessarily changed or removed.
- Verify the selected target file exists.
- Verify the root cause is addressed.
- Verify relevant tests pass.

PRINCIPLE
Produce the smallest, safest, maintainable patch that an experienced
open-source maintainer would reasonably accept."""


ProposalErrorKind = Literal[
    "bad_reply",
    "output_cut_off",
    "edit_did_not_match",
    "no_change",
    "syntax_error",
]


class ProposalResponse(BaseModel):
    """One fix-generation response and the result of validating it."""

    attempt: int
    valid: bool
    raw_response: str | None = None
    parsed_proposal: Any | None = None
    validation_error: str | None = None
    error_kind: ProposalErrorKind | None = None


class ProposalValidationError(MalformedProviderResponse):
    """Every fix-generation response failed schema validation."""

    def __init__(
        self,
        message: str,
        proposal_attempts: list[ProposalResponse],
        exploration_steps: list[ExplorationStep] | None = None,
    ) -> None:
        super().__init__(message)
        self.proposal_attempts = list(proposal_attempts)
        self.exploration_steps = list(exploration_steps or [])


class EditsRejectedError(ProposalValidationError):
    """Well-formed proposals whose edits never produced a usable file."""


class ExplorationStep(BaseModel):
    """One repository tool call made while exploring for a fix."""

    tool: Literal["read_file", "list_directory", "search_code"]
    arguments: dict[str, str]
    ok: bool
    result_size: int
    result_unit: Literal["characters", "entries", "lines"]
    error: str | None = None


class FixResult(BaseModel):
    """Validated, un-applied edits to one file, with its text before and after."""

    file_path: str
    original_content: str
    new_content: str
    reasoning: str
    edits: list[TextEdit] = []
    exploration_rounds: int = 0
    exploration_steps: list[ExplorationStep] = []
    proposal_attempts: list[ProposalResponse] = []


def _attach_exploration(
    error: Exception, steps: list[ExplorationStep]
) -> None:
    """Attach a snapshot of the current exploration trajectory to an error."""
    try:
        error.exploration_steps = list(steps)
    except Exception:
        pass


def _record_exploration(
    steps: list[ExplorationStep],
    tool: Literal["read_file", "list_directory", "search_code"],
    arguments: dict[str, str],
    result_size: int,
    result_unit: Literal["characters", "entries", "lines"],
    error: str | None = None,
) -> None:
    """Append one exploration step to the caller's trajectory list."""
    steps.append(
        ExplorationStep(
            tool=tool,
            arguments=arguments,
            ok=error is None,
            result_size=result_size,
            result_unit=result_unit,
            error=error,
        )
    )


def _tool_result_char_limit(provider: object) -> int:
    """Return the character budget for one tool result.

    A single result may use about 10% of the provider's input-token limit, at
    two characters per token.  Real source text tokenizes at roughly three to
    four characters per token, so the cap stays below the budget the request
    counter measures.
    """
    max_input_tokens = getattr(provider, "max_input_tokens", None)
    if not isinstance(max_input_tokens, int) or max_input_tokens <= 0:
        return DEFAULT_TOOL_RESULT_MAX_CHARS
    budget_tokens = int(max_input_tokens * _TOOL_RESULT_INPUT_FRACTION)
    return max(1_000, budget_tokens * _CHARS_PER_ESTIMATED_TOKEN)


def _truncated_text(text: str, max_chars: int | None) -> str:
    """Cut text to a character budget with a visible truncation marker."""
    if max_chars is None or len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n[truncated: {len(text) - max_chars} more chars]"


def _history_without_unanswered_calls(history: list[Any]) -> list[Any]:
    """Drop trailing function calls that have no function responses.

    The Gemini SDK records a model turn whose function calls were never
    executed when automatic function calling reaches its remote-call budget.
    Sending that turn into the fix request would leave a function call without
    a response, so keep only its text parts and drop the call.
    """
    if not history:
        return history
    last = history[-1]
    parts = list(getattr(last, "parts", None) or [])
    if getattr(last, "role", None) != "model" or not any(
        getattr(part, "function_call", None) is not None for part in parts
    ):
        return history
    text_parts = [part for part in parts if getattr(part, "text", None)]
    if not text_parts:
        return list(history[:-1])
    return [*history[:-1], last.model_copy(update={"parts": text_parts})]


class _FixProposal(BaseModel):
    """The fields the model must return before local file content is attached."""

    file_path: str
    edits: list[TextEdit] = Field(min_length=1)
    reasoning: str


_PROPOSAL_EXAMPLE = json.dumps(
    {
        "file_path": "shapes/area.py",
        "edits": [
            {
                "old_text": "def area(width, height):\n    return width + height\n",
                "new_text": "def area(width, height):\n    return width * height\n",
            }
        ],
        "reasoning": "The area is the product of the sides, not their sum.",
    }
)
_PROPOSAL_FORMAT = f"""Reply with one JSON object that has exactly these keys:
- `file_path`: the one existing, non-test file to change, relative to the
  repository root.
- `edits`: a non-empty list of objects with `old_text` and `new_text`.
- `reasoning`: a short explanation of the root cause and the fix.

Rules for `edits`:
- `old_text` is copied exactly from the current file, with its indentation, and
  must occur exactly once in it. Add neighbouring lines if it is not unique.
- `new_text` replaces `old_text`. Repeat any copied lines you want to keep.
- Never include the `L12|` line-number prefixes.
- Include only the lines around the change. Never return the whole file.
- Every edit is matched against the current file, so edits must not overlap.

Example of a valid reply (an invented file, shown only for its format):
{_PROPOSAL_EXAMPLE}"""
_PROPOSAL_REQUEST = "Now output your proposed fix as JSON.\n\n" + _PROPOSAL_FORMAT


def read_file(
    repo_path: str, file_path: str, *, _max_chars: int | None = None
) -> str:
    """Return a repository file's contents without allowing path traversal.

    ``_max_chars`` caps the returned text and appends a truncation marker.
    """
    path = resolve_repository_path(repo_path, file_path)
    if not path.is_file():
        raise ValueError(f"File does not exist: {file_path}")
    return _truncated_text(path.read_text(encoding="utf-8"), _max_chars)


def _read_exact_text(path: Path) -> str:
    """Read UTF-8 text without translating its line endings."""
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as error:
        raise EditRejected(
            "edit_did_not_match",
            f"{path.name} is not UTF-8 text and cannot be edited.",
        ) from error


def _line_argument(name: str, value: Any) -> int | None:
    """Accept a whole number, also as text, for one line argument."""
    if value is None or value == "":
        return None
    try:
        if isinstance(value, bool) or int(value) != float(value):
            raise ValueError
        return int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a whole line number.") from None


def read_file_lines(
    repo_path: str,
    file_path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    *,
    _max_chars: int | None = None,
) -> str:
    """Return numbered lines of a file and say how to read the rest.

    ``start_line`` and ``end_line`` are 1-based and inclusive. ``_max_chars``
    caps the numbered lines; output is cut between lines, and the header names
    the exact range to request next.
    """
    text = read_file(repo_path, file_path)
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    total = len(lines)
    start_line = _line_argument("start_line", start_line)
    end_line = _line_argument("end_line", end_line)
    if total == 0:
        return f"[{file_path}: the file is empty (0 lines)]"
    first = 1 if start_line is None else start_line
    last = total if end_line is None else min(end_line, total)
    if first < 1:
        raise ValueError("start_line must be at least 1.")
    if first > total:
        raise ValueError(
            f"start_line {first} is past the end of {file_path}, which has "
            f"{total} lines. Request a range within 1-{total}."
        )
    if end_line is not None and end_line < first:
        raise ValueError(
            f"end_line {end_line} is before start_line {first}."
        )

    shown: list[str] = []
    used_chars = 0
    for number in range(first, last + 1):
        line = numbered_line(number, lines[number - 1])
        if _max_chars is not None and used_chars + len(line) > _max_chars:
            if shown:
                break
            # One line larger than the whole budget still has to make progress.
            hidden = len(line) - _max_chars
            shown.append(
                f"{line[:_max_chars]}[line {number} cut: {hidden} more chars]"
            )
            break
        shown.append(line)
        used_chars += len(line) + 1
    shown_last = first + len(shown) - 1
    header = f"[{file_path}: lines {first}-{shown_last} of {total}"
    if shown_last < last:
        header += (
            f"; output was cut. To continue, read start_line={shown_last + 1}, "
            f"end_line={last}"
        )
    elif shown_last < total:
        header += f"; the file continues at start_line={shown_last + 1}"
    return header + "]\n" + "\n".join(shown)


def list_directory(
    repo_path: str, dir_path: str = ".", *, _max_chars: int | None = None
) -> list[str]:
    """Return the names directly contained in a repository directory.

    ``_max_chars`` caps the returned entries and appends a truncation marker.
    """
    path = resolve_repository_path(repo_path, dir_path)
    if not path.is_dir():
        raise ValueError(f"Directory does not exist: {dir_path}")
    entries = sorted(entry.name for entry in path.iterdir())
    if _max_chars is None:
        return entries
    selected: list[str] = []
    used_chars = 0
    for entry in entries:
        if used_chars + len(entry) > _max_chars:
            break
        selected.append(entry)
        used_chars += len(entry) + 1
    remaining = sum(len(entry) + 1 for entry in entries) - used_chars
    if remaining <= 0:
        return selected
    return [*selected, f"[truncated: {remaining} more chars]"]


def search_code(
    repo_path: str, query: str, *, _max_chars: int | None = None
) -> list[str]:
    """Return up to 50 ``grep -rn`` matches for a query in the repository.

    ``_max_chars`` bounds the total characters, because a single matching line
    can be megabytes long, and appends a truncation marker.
    """
    root = repository_root(repo_path)
    if not query:
        raise ValueError("Search query must not be empty.")

    result = subprocess.run(
        ["grep", "-rn", "--", query, str(root)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise ValueError(f"Code search failed: {result.stderr.strip()}")
    lines = result.stdout.splitlines()
    selected: list[str] = []
    used_chars = 0
    truncated = len(lines) > 50
    for line in lines[:50]:
        if _max_chars is not None and used_chars + len(line) > _max_chars:
            available = _max_chars - used_chars
            if available > 0:
                selected.append(line[:available])
                used_chars += available
            truncated = True
            break
        selected.append(line)
        used_chars += len(line) + 1
    if not truncated:
        return selected
    remaining = max(0, len(result.stdout) - used_chars)
    return [*selected, f"[truncated: {remaining} more chars]"]


def _parse_proposal(response: object) -> _FixProposal:
    """Extract Gemini's structured response or report an exhausted tool loop."""
    return parse_structured_response(response, _FixProposal)


def _bounded_text(text: str, limit: int) -> str:
    """Cap diagnostic text while keeping a visible truncation marker."""
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _validation_error_text(error: Exception) -> str:
    """Describe schema failures without embedding the rejected input value."""
    if isinstance(error, ValidationError):
        parts: list[str] = []
        for detail in error.errors(include_input=False, include_url=False):
            location = ".".join(str(part) for part in detail.get("loc", ()))
            message = str(detail.get("msg", "invalid value"))
            parts.append(f"{location}: {message}" if location else message)
        if parts:
            return "; ".join(parts)
    return str(error)


def _json_safe(value: Any) -> Any:
    """Convert a provider value into JSON-serializable data for an artifact."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return str(value)


def _response_text(response: Any) -> str | None:
    """Return the model's raw answer text when the provider exposed it."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        return parsed.model_dump_json()
    if isinstance(parsed, (dict, list)):
        return json.dumps(parsed, ensure_ascii=False, default=str)
    if isinstance(parsed, str):
        return parsed
    text = getattr(response, "text", None)
    if isinstance(text, str) and text:
        return text
    choices = getattr(response, "choices", None)
    if isinstance(choices, (list, tuple)) and choices:
        content = getattr(getattr(choices[0], "message", None), "content", None)
        if isinstance(content, str):
            return content
    return None


def _parsed_proposal_value(response: Any) -> Any | None:
    """Return the provider's parsed proposal, even when schema validation fails."""
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        return _json_safe(parsed)
    text = _response_text(response)
    return reply_json(text) if text else None


def _reply_error(response: Any, error: Exception) -> tuple[ProposalErrorKind, str]:
    """Classify an unusable reply and describe what is wrong with it."""
    detail = _validation_error_text(error)
    # Without a stop reason, only JSON that had really begun counts as cut off.
    unfinished = "EOF while parsing" in detail and re.search(
        r'\{\s*"', _response_text(response) or ""
    )
    if reply_was_cut_off(response) or unfinished:
        tokens = normalize_usage(response).output_tokens
        amount = f" after {tokens} output tokens" if tokens else ""
        return "output_cut_off", (
            f"The reply was cut off{amount}, before the JSON was complete "
            f"({detail})"
        )
    value = _parsed_proposal_value(response)
    if isinstance(value, dict):
        if set(value) == {"type"}:
            detail += (
                ". The reply repeated the response-format setting instead of "
                "answering with a proposal"
            )
        elif "new_content" in value and "edits" not in value:
            detail += (
                ". `new_content` is not accepted; whole-file replacements were "
                "replaced by `edits`"
            )
        else:
            keys = ", ".join(sorted(str(key) for key in value)[:10])
            detail += f". The reply had only these keys: {keys or 'none'}"
    return "bad_reply", detail


def _proposal_retry_prompt(kind: ProposalErrorKind, error: str) -> str:
    """Explain one rejected proposal and what a valid one looks like."""
    if kind == "output_cut_off":
        reason = _bounded_text(error, _PROPOSAL_ERROR_MAX_CHARS)
        return (
            f"Your previous response could not be validated: {reason}\n\n"
            "Think briefly and answer with a much shorter reply: only the few "
            "lines that change, never the whole file.\n\n" + _PROPOSAL_FORMAT
        )
    if kind == "bad_reply":
        reason = _bounded_text(error, _PROPOSAL_ERROR_MAX_CHARS)
        return (
            "Your previous response could not be validated as a fix proposal: "
            f"{reason}\n\n"
            "`file_path`, `edits`, and `reasoning` are all required and must "
            "not be null, empty, or omitted.\n\n" + _PROPOSAL_FORMAT
        )
    return (
        "Your proposed edits were rejected and no file was changed. The file "
        "still has its original text.\n\n"
        f"{_bounded_text(error, _EDIT_ERROR_MAX_CHARS)}\n\n"
        "Return the complete corrected proposal, including the edits that were "
        "already fine.\n\n" + _PROPOSAL_FORMAT
    )


def _proposal_retry_contents(
    contents: Any,
    response: Any,
    kind: ProposalErrorKind,
    error: str,
    proposal: _FixProposal | None = None,
) -> Any:
    """Append corrective instructions, and the failed answer if it is useful.

    A cut-off or unrelated answer is described but not repeated: showing it as
    the model's own turn invites the same answer again. A proposal that parsed
    is shown in full, because the model is asked to correct it.
    """
    instruction = _proposal_retry_prompt(kind, error)
    value = _parsed_proposal_value(response)
    previous = None
    if proposal is not None:
        previous = proposal.model_dump_json()
    elif kind != "output_cut_off" and isinstance(value, dict) and "edits" in value:
        previous = _bounded_text(
            _response_text(response) or "", _PROPOSAL_REPLY_MAX_CHARS
        )
    if isinstance(contents, list) and contents and isinstance(contents[0], dict):
        replay = [{"role": "assistant", "content": previous}] if previous else []
        return [*contents, *replay, {"role": "user", "content": instruction}]
    if isinstance(contents, list):
        replay = (
            [types.Content(role="model", parts=[types.Part.from_text(text=previous)])]
            if previous
            else []
        )
        return [
            *contents,
            *replay,
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=instruction)],
            ),
        ]
    return instruction


def propose_fix(
    repo_path: str,
    issue_title: str,
    issue_body: str,
    client: object,
    *,
    test_command: list[str] | None = None,
    protected_paths: list[str] | None = None,
    exploration_steps: list[ExplorationStep] | None = None,
    max_validation_retries: int = DEFAULT_PROPOSAL_VALIDATION_RETRIES,
    max_edit_repairs: int = DEFAULT_EDIT_REPAIRS,
) -> FixResult:
    """Use llm tool calling to propose, but not apply, a bug fix.

    Replies that are not a proposal and proposals whose edits cannot be applied
    have separate, small retry budgets. Neither runs the test command.
    """
    root = repository_root(repo_path)
    if not issue_title.strip():
        raise ValueError("Issue title must be provided.")
    if max_validation_retries < 0:
        raise ValueError("max_validation_retries must not be negative.")
    if max_edit_repairs < 0:
        raise ValueError("max_edit_repairs must not be negative.")

    provider = coerce_provider(client)
    max_result_chars = _tool_result_char_limit(provider)
    steps = exploration_steps if exploration_steps is not None else []

    def repository_read_file(
        file_path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Read a file, or part of it, relative to the repository being investigated.

        start_line and end_line are optional, 1-based, and inclusive; omit both
        to read from the top. Each line is shown as `L12|code`, where `L12|` is
        a line number and not part of the file. The first output line gives the
        total line count and, when output was cut, the range to request next.
        """
        arguments = {"path": file_path}
        if start_line is not None:
            arguments["start_line"] = str(start_line)
        if end_line is not None:
            arguments["end_line"] = str(end_line)
        try:
            content = read_file_lines(
                str(root), file_path, start_line, end_line,
                _max_chars=max_result_chars,
            )
        except Exception as error:
            _record_exploration(
                steps, "read_file", arguments, 0, "characters",
                error=str(error),
            )
            raise
        _record_exploration(
            steps, "read_file", arguments, len(content), "characters"
        )
        return content

    def repository_list_directory(dir_path: str = ".") -> list[str]:
        """List a directory relative to the repository being investigated."""
        try:
            entries = list_directory(
                str(root), dir_path, _max_chars=max_result_chars
            )
        except Exception as error:
            _record_exploration(
                steps, "list_directory", {"dir_path": dir_path}, 0, "entries",
                error=str(error),
            )
            raise
        _record_exploration(
            steps, "list_directory", {"dir_path": dir_path}, len(entries), "entries"
        )
        return entries

    def repository_search_code(query: str) -> list[str]:
        """Search source code relative to the repository being investigated."""
        try:
            matches = search_code(str(root), query, _max_chars=max_result_chars)
        except Exception as error:
            _record_exploration(
                steps, "search_code", {"query": query}, 0, "lines",
                error=str(error),
            )
            raise
        _record_exploration(
            steps, "search_code", {"query": query}, len(matches), "lines"
        )
        return matches

    try:
        exploration, _, exploration_rounds = provider.explore(
            _SYSTEM_INSTRUCTION,
            f"Issue title: {issue_title}\n\nIssue body:\n{issue_body or '(No issue body was provided.)'}",
            [repository_read_file, repository_list_directory, repository_search_code],
        )
    except Exception as error:
        _attach_exploration(error, steps)
        raise
    if hasattr(exploration, "get_history"):
        contents = _history_without_unanswered_calls(exploration.get_history()) + [
            types.Content(
                role="user", parts=[types.Part.from_text(text=_PROPOSAL_REQUEST)]
            )
        ]
    else:
        contents = exploration + [{"role": "user", "content": _PROPOSAL_REQUEST}]

    proposal_attempts: list[ProposalResponse] = []
    bad_replies = 0
    rejected_edits = 0
    while True:
        response_number = len(proposal_attempts) + 1
        purpose = (
            "fix_generation"
            if response_number == 1
            else "fix_generation_repair"
        )
        try:
            response = provider.structured(
                _SYSTEM_INSTRUCTION,
                contents,
                _FixProposal,
                purpose,
            )
        except Exception as error:
            # A provider rejection is not a malformed proposal and must not be
            # retried as one, but earlier invalid answers are still useful.
            if proposal_attempts:
                try:
                    error.proposal_attempts = list(proposal_attempts)
                except Exception:
                    pass
            _attach_exploration(error, steps)
            raise

        record = ProposalResponse(
            attempt=response_number,
            valid=True,
            raw_response=_response_text(response),
            parsed_proposal=_parsed_proposal_value(response),
        )
        proposal_attempts.append(record)
        try:
            proposal = _parse_proposal(response)
        except ValueError as error:
            kind, validation_error = _reply_error(response, error)
            record.valid = False
            record.error_kind = kind
            record.validation_error = validation_error
            bad_replies += 1
            if bad_replies <= max_validation_retries:
                contents = _proposal_retry_contents(
                    contents, response, kind, validation_error
                )
                continue
            last_error = _bounded_text(
                validation_error, _PROPOSAL_ERROR_MAX_CHARS
            )
            raise ProposalValidationError(
                "Fix proposal failed schema validation after "
                f"{bad_replies} attempt(s); the model did not return a "
                f"complete, valid proposal: {last_error}",
                proposal_attempts,
                exploration_steps=list(steps),
            ) from error

        # Local validation: reject hallucinated paths and protected test files
        # before any repository content is read into a proposal.
        try:
            rejection = proposal_rejection(
                str(root), proposal.file_path, test_command, protected_paths
            )
        except (ValueError, OSError) as error:
            # Outside the repository, or not a usable path at all.
            rejection = ("nonexistent_path", f"Invalid file path: {error}")
        if rejection is not None:
            kind, reason = rejection
            rejection_error = RejectedProposalError(
                proposal.file_path, kind, reason
            )
            rejection_error.proposal_attempts = list(proposal_attempts)
            _attach_exploration(rejection_error, steps)
            raise rejection_error

        try:
            original_content = _read_exact_text(
                resolve_repository_path(str(root), proposal.file_path)
            )
            new_content = build_new_content(
                proposal.file_path, original_content, proposal.edits
            )
        except EditRejected as error:
            record.valid = False
            record.error_kind = error.kind
            record.validation_error = str(error)
            rejected_edits += 1
            if rejected_edits <= max_edit_repairs:
                contents = _proposal_retry_contents(
                    contents, response, error.kind, str(error), proposal
                )
                continue
            raise EditsRejectedError(
                f"Proposed edits to {proposal.file_path} were rejected "
                f"{rejected_edits} time(s) and no file was changed: "
                f"{_bounded_text(str(error), _PROPOSAL_ERROR_MAX_CHARS)}",
                proposal_attempts,
                exploration_steps=list(steps),
            ) from error

        return FixResult(
            file_path=proposal.file_path,
            original_content=original_content,
            new_content=new_content,
            reasoning=proposal.reasoning,
            edits=proposal.edits,
            exploration_rounds=exploration_rounds,
            exploration_steps=list(steps),
            proposal_attempts=proposal_attempts,
        )
