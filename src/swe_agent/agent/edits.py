"""Validate targeted text edits and apply them to one file in memory.

Nothing in this module touches the disk. Either every edit of a proposal is
valid and the complete new file text is returned, or ``EditRejected`` explains
what the model has to change.
"""

from __future__ import annotations

import ast
import difflib
import re
import warnings
from bisect import bisect_left
from collections import Counter
from typing import Literal

from pydantic import BaseModel


EditRejectionKind = Literal["edit_did_not_match", "no_change", "syntax_error"]

_PYTHON_SUFFIXES = (".py", ".pyi")
_EXCERPT_CONTEXT_LINES = 3
_EXCERPT_MAX_LINES = 40
_EXCERPT_MAX_CHARS = 3_000
_MAX_LISTED_MATCHES = 5
_CLOSE_MATCH_MAX_LINES = 20_000
_MAX_VOTES_PER_LINE = 50

# Reads show ``L12|source``. The prefix is never part of the file. The bare
# form ``12|`` can be real content, so it only counts at its own line number.
_GUTTER = re.compile(r"^[ \t]*(L\d+\|)", re.MULTILINE)
_BARE_GUTTER = re.compile(r"^(\d+)\|")


class TextEdit(BaseModel):
    """Replace one exact, unique piece of a file with new text."""

    old_text: str
    new_text: str


class EditRejected(ValueError):
    """A proposal's edits were rejected before any file was written."""

    def __init__(self, kind: EditRejectionKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def numbered_line(number: int, line: str) -> str:
    """Return one source line behind the gutter used for file reading."""
    return f"L{number}|{line}"


def _copied_gutter(
    old_text: str, new_text: str, first_line: int, at_line_start: bool
) -> str | None:
    """Return a line-number prefix that new_text would add to the file."""
    known = set(_GUTTER.findall(old_text))
    for prefix in _GUTTER.findall(new_text):
        if prefix not in known:
            return prefix
    lines = new_text.split("\n")
    last_line = first_line + max(len(lines), old_text.count("\n") + 1)
    old_lines = old_text.split("\n")
    for index, line in enumerate(lines):
        match = _BARE_GUTTER.match(line)
        if match is None or (index == 0 and not at_line_start):
            continue
        prefix = match.group(0)
        if first_line <= int(match.group(1)) <= last_line and not any(
            old.startswith(prefix) for old in old_lines
        ):
            return prefix
    return None


class _NormalizedText:
    """File text with ``\\n`` line endings that maps back to the original.

    The model reads and writes ``\\n``. Edits are matched in that form and then
    spliced into the original, so every line outside an edit keeps its bytes.
    """

    def __init__(self, original: str) -> None:
        self.original = original
        self.text = original.replace("\r\n", "\n").replace("\r", "\n")
        # Normalized offsets of the newlines that are two characters long.
        self._long_newlines = [
            match.start() - index
            for index, match in enumerate(re.finditer("\r\n", original))
        ]

    def offset(self, position: int) -> int:
        """Return the original offset of a normalized one."""
        return position + bisect_left(self._long_newlines, position)

    def newline_at(self, position: int) -> str:
        """Return the line ending in use at a normalized offset."""
        index = self.text.find("\n", position)
        if index == -1:
            index = self.text.rfind("\n")
        if index == -1:
            return "\n"
        return self.original[self.offset(index):self.offset(index + 1)]


def _match_positions(content: str, text: str) -> list[int]:
    """Return every start offset of text, including overlapping matches."""
    positions: list[int] = []
    start = content.find(text)
    while start != -1:
        positions.append(start)
        start = content.find(text, start + 1)
    return positions


def _line_number(content: str, position: int) -> int:
    return content.count("\n", 0, position) + 1


def _split_lines(content: str) -> list[str]:
    """Split into lines the way the read tool counts them."""
    lines = content.split("\n")
    if len(lines) > 1 and lines[-1] == "":
        lines.pop()
    return lines


def _excerpt(content: str, first: int, last: int) -> str:
    """Return bounded raw lines (1-based, inclusive) labelled by their range."""
    lines = _split_lines(content)
    first = min(max(1, first), len(lines))
    last = min(len(lines), max(first, last), first + _EXCERPT_MAX_LINES - 1)
    text = "\n".join(lines[first - 1:last])
    if len(text) > _EXCERPT_MAX_CHARS:
        text = text[:_EXCERPT_MAX_CHARS] + "\n[excerpt cut]"
    return f"Lines {first}-{last} of the file are exactly:\n<<<\n{text}\n>>>"


def _closest_excerpt(content: str, old_text: str) -> str | None:
    """Show the real text nearest to an ``old_text`` that matched nothing."""
    lines = _split_lines(content)
    if len(lines) > _CLOSE_MATCH_MAX_LINES:
        return None
    by_text: dict[str, list[int]] = {}
    for index, line in enumerate(lines):
        if line.strip():
            by_text.setdefault(line.strip(), []).append(index)
    old_lines = _split_lines(old_text)
    wanted = [
        (offset, line.strip())
        for offset, line in enumerate(old_lines)
        if line.strip()
    ]
    if not wanted:
        return None

    # Each shared line votes for where the block would start; longer lines are
    # better evidence than common ones such as ``else:``.
    votes: Counter[int] = Counter()
    for offset, text in wanted:
        for index in by_text.get(text, [])[:_MAX_VOTES_PER_LINE]:
            votes[index - offset] += len(text)
    start, weight = votes.most_common(1)[0] if votes else (0, 0)
    if weight * 3 < sum(len(text) for _, text in wanted):
        # Too little agrees exactly, so look for a similar line instead.
        offset, longest = max(wanted, key=lambda item: len(item[1]))
        close = difflib.get_close_matches(longest, by_text, n=1, cutoff=0.6)
        if close:
            start = by_text[close[0]][0] - offset
        elif not votes:
            return None

    # Centre a long block on its first difference, where the mistake is.
    first, last = start, start + len(old_lines) - 1
    if len(old_lines) + 2 * _EXCERPT_CONTEXT_LINES > _EXCERPT_MAX_LINES:
        for offset, line in enumerate(old_lines):
            index = start + offset
            if not 0 <= index < len(lines) or lines[index] != line:
                first = max(start, index - _EXCERPT_MAX_LINES // 2)
                break
    return _excerpt(
        content,
        first + 1 - _EXCERPT_CONTEXT_LINES,
        last + 1 + _EXCERPT_CONTEXT_LINES,
    )


def _no_match_message(label: str, content: str, old_text: str) -> str:
    without_numbers = re.sub(r"(?m)^[ \t]*L?\d+\|", "", old_text)
    if _GUTTER.search(old_text) or (
        without_numbers != old_text
        and without_numbers.strip()
        and without_numbers in content
    ):
        return (
            f"{label}: old_text contains line-number prefixes such as `L12|`. "
            "They are added by the read tool and are not in the file. Remove "
            "them and copy only the text after the `|`."
        )
    message = (
        f"{label}: old_text was not found in the file (0 matches). It must be "
        "copied exactly, including indentation, quotes, and blank lines."
    )
    excerpt = _closest_excerpt(content, old_text)
    return message if excerpt is None else f"{message} The closest text: {excerpt}"


def _many_matches_message(
    label: str, content: str, positions: list[int]
) -> str:
    # Line numbers are counted only for the matches that are shown.
    numbers = [
        _line_number(content, position)
        for position in positions[:_MAX_LISTED_MATCHES]
    ]
    shown = ", ".join(str(number) for number in numbers)
    if len(positions) > len(numbers):
        shown += ", ..."
    excerpts = "\n".join(
        _excerpt(
            content,
            number - _EXCERPT_CONTEXT_LINES,
            number + _EXCERPT_CONTEXT_LINES,
        )
        for number in dict.fromkeys(numbers[:2])
    )
    return (
        f"{label}: old_text matches {len(positions)} places (starting at lines "
        f"{shown}) but must match exactly one. Include more of the "
        f"surrounding lines so that it is unique.\n{excerpts}"
    )


def _trimmed(old_text: str, new_text: str) -> tuple[int, int]:
    """Return the lengths of the start and end that both texts share."""
    limit = min(len(old_text), len(new_text))
    start = 0
    while start < limit and old_text[start] == new_text[start]:
        start += 1
    end = 0
    while end < limit - start and old_text[-1 - end] == new_text[-1 - end]:
        end += 1
    return start, end


def apply_edits(original_content: str, edits: list[TextEdit]) -> str:
    """Return the file text with every edit applied, or reject all of them.

    Every ``old_text`` is matched against the original text, never against the
    result of an earlier edit, so the order of edits does not matter and one
    edit cannot create or remove a match for another.
    """
    if not edits:
        raise EditRejected("no_change", "The edits list is empty.")

    source = _NormalizedText(original_content)
    content = source.text

    problems: list[tuple[EditRejectionKind, str]] = []
    spans: list[tuple[int, int, str, int]] = []
    for number, edit in enumerate(edits, start=1):
        label = f"Edit {number}"
        old_text = _NormalizedText(edit.old_text).text
        new_text = _NormalizedText(edit.new_text).text
        if old_text == new_text:
            problems.append((
                "no_change",
                f"{label}: old_text and new_text are identical, so the edit "
                "changes nothing.",
            ))
            continue
        if not old_text:
            # An empty file has no text to anchor on; nothing unseen is lost.
            if not content and len(edits) == 1:
                spans.append((0, 0, new_text, number))
                continue
            problems.append((
                "edit_did_not_match",
                f"{label}: old_text is empty. Copy the exact existing text to "
                "replace. To insert code, include a neighbouring line in both "
                "old_text and new_text.",
            ))
            continue
        positions = _match_positions(content, old_text)
        if (
            not positions
            and old_text.endswith("\n")
            and content.endswith(old_text[:-1])
            and old_text != "\n"
        ):
            # Only the last line can lack a newline, and reads do not show it.
            old_text = old_text[:-1]
            new_text = new_text.removesuffix("\n")
            positions = [len(content) - len(old_text)]
        if not positions:
            problems.append((
                "edit_did_not_match", _no_match_message(label, content, old_text)
            ))
        elif len(positions) > 1:
            problems.append((
                "edit_did_not_match",
                _many_matches_message(label, content, positions),
            ))
        else:
            start = positions[0]
            prefix = _copied_gutter(
                old_text,
                new_text,
                _line_number(content, start),
                start == 0 or content[start - 1] == "\n",
            )
            if prefix is not None:
                problems.append((
                    "edit_did_not_match",
                    f"{label}: new_text contains line-number prefixes such as "
                    f"`{prefix}`. They are added by the read tool and must "
                    "never be written to the file. Remove them.",
                ))
                continue
            spans.append((start, start + len(old_text), new_text, number))

    spans.sort()
    for before, after in zip(spans, spans[1:]):
        if after[0] < before[1]:
            problems.append((
                "edit_did_not_match",
                f"Edits {before[3]} and {after[3]} change overlapping text. "
                "Merge them into one edit.",
            ))
    if problems:
        raise EditRejected(
            problems[0][0], "\n\n".join(message for _, message in problems)
        )

    pieces: list[str] = []
    expected: list[str] = []
    cursor = 0
    shown_cursor = 0
    for start, end, new_text, _ in spans:
        # Replace only what differs, so shared lines keep their own endings.
        same_start, same_end = _trimmed(content[start:end], new_text)
        first, last = start + same_start, end - same_end
        inserted = new_text[same_start:len(new_text) - same_end]
        pieces.append(original_content[cursor:source.offset(first)])
        pieces.append(inserted.replace("\n", source.newline_at(first)))
        cursor = source.offset(last)
        expected.extend((content[shown_cursor:start], new_text))
        shown_cursor = end
    pieces.append(original_content[cursor:])
    expected.append(content[shown_cursor:])
    updated = "".join(pieces)
    if _NormalizedText(updated).text != "".join(expected):
        # In a file that mixes lone CRs with other endings, a CR and an LF can
        # end up side by side and merge. The text matters more than its endings.
        updated = "".join(expected)
    if updated == original_content:
        raise EditRejected(
            "no_change", "Together the edits leave the file unchanged."
        )
    return updated


def _syntax_warnings(content: str) -> list[tuple[str, str, int]]:
    """Parse Python source; return each warning's text, source line and number."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Bytes let the parser handle a byte-order mark and a coding line.
        ast.parse(content.encode("utf-8"))
    lines = _NormalizedText(content).text.split("\n")
    return [
        (
            str(item.message),
            lines[item.lineno - 1] if 0 < item.lineno <= len(lines) else "",
            item.lineno,
        )
        for item in caught
        if issubclass(item.category, (SyntaxWarning, DeprecationWarning))
    ]


def check_python_syntax(
    file_path: str, original_content: str, new_content: str
) -> None:
    """Reject a Python result that does not parse.

    An invalid escape such as ``"\\W"`` is only a warning to the parser but
    fails test suites that turn warnings into errors, so a warning that the
    original file did not have is rejected too.
    """
    if not file_path.lower().endswith(_PYTHON_SUFFIXES):
        return
    try:
        new_warnings = _syntax_warnings(new_content)
    except (RecursionError, MemoryError):
        # The parser ran out of room; that says nothing about the syntax.
        return
    except (SyntaxError, ValueError) as error:
        line = getattr(error, "lineno", None)
        where = f" at line {line}" if line else ""
        message = (
            "The edits were not applied because the resulting file is not "
            f"valid Python: {type(error).__name__}{where}: "
            f"{getattr(error, 'msg', None) or error}."
        )
        if line:
            message += " In the edited result: " + _excerpt(
                _NormalizedText(new_content).text,
                line - _EXCERPT_CONTEXT_LINES,
                line + _EXCERPT_CONTEXT_LINES,
            )
        raise EditRejected("syntax_error", message) from error
    if not new_warnings:
        return
    try:
        known = Counter(
            (text, line) for text, line, _ in _syntax_warnings(original_content)
        )
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        known = Counter()
    for text, line, number in new_warnings:
        if known[(text, line)] > 0:
            known[(text, line)] -= 1
            continue
        advice = (
            " Use a raw string or escape the backslash."
            if "escape" in text
            else ""
        )
        raise EditRejected(
            "syntax_error",
            "The edits were not applied because they add Python code that the "
            f"parser warns about at line {number}: {text}.{advice}",
        )


def build_new_content(
    file_path: str, original_content: str, edits: list[TextEdit]
) -> str:
    """Apply edits in memory and check the result before it may be written."""
    new_content = apply_edits(original_content, edits)
    try:
        new_content.encode("utf-8")
    except UnicodeEncodeError as error:
        raise EditRejected(
            "syntax_error",
            "The edits were not applied because new_text contains a character "
            f"that cannot be saved as UTF-8 ({error.reason}).",
        ) from error
    check_python_syntax(file_path, original_content, new_content)
    return new_content
