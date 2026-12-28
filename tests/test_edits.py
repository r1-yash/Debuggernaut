"""Tests for matching, applying, and rejecting targeted edits."""

from __future__ import annotations

import time

import pytest

from swe_agent.agent.edits import (
    EditRejected,
    TextEdit,
    apply_edits,
    build_new_content,
)


SOURCE = (
    "def add(a, b):\n"
    "    return a - b\n"
    "\n"
    "\n"
    "def scale(a, b):\n"
    "    return a - b * 2\n"
    "\n"
    "\n"
    "def name():\n"
    '    return "calc"\n'
)


def _edit(old_text: str, new_text: str) -> TextEdit:
    return TextEdit(old_text=old_text, new_text=new_text)


def _rejected(content: str, *edits: TextEdit) -> EditRejected:
    with pytest.raises(EditRejected) as caught:
        apply_edits(content, list(edits))
    return caught.value


def test_one_match_changes_only_that_text() -> None:
    result = apply_edits(
        SOURCE, [_edit("    return a - b\n\n", "    return a + b\n\n")]
    )
    assert result == SOURCE.replace("return a - b\n", "return a + b\n", 1)


def test_zero_matches_is_rejected_with_the_closest_real_text() -> None:
    error = _rejected(
        SOURCE, _edit('def name():\n  return "calc"\n', "def name():\n")
    )
    assert error.kind == "edit_did_not_match"
    assert "Edit 1" in str(error)
    assert "0 matches" in str(error)
    # The repair request has no tools, so it needs the real text to copy.
    assert 'def name():\n    return "calc"' in str(error)


def test_unrelated_text_is_rejected_without_a_misleading_excerpt() -> None:
    error = _rejected(SOURCE, _edit("zzzz qqqq 12345", "x"))
    assert "0 matches" in str(error)
    assert "closest" not in str(error)


def test_several_matches_are_rejected_with_their_lines() -> None:
    error = _rejected(SOURCE, _edit("    return a - b", "    return a + b"))
    assert error.kind == "edit_did_not_match"
    assert "matches 2 places" in str(error)
    assert "lines 2, 6" in str(error)
    assert "def scale(a, b):" in str(error)


def test_overlapping_occurrences_count_as_several_matches() -> None:
    assert "matches 2 places" in str(_rejected("aaa", _edit("aa", "b")))


def test_several_edits_apply_in_any_order() -> None:
    edits = [
        _edit('return "calc"', 'return "calculator"'),
        _edit("def add(a, b):\n    return a - b", "def add(a, b):\n    return a + b"),
    ]
    expected = SOURCE.replace("a - b\n", "a + b\n", 1).replace(
        '"calc"', '"calculator"'
    )
    assert apply_edits(SOURCE, edits) == expected
    assert apply_edits(SOURCE, edits[::-1]) == expected


def test_edits_match_the_original_file_not_each_other() -> None:
    # Applied one after the other, "b" would match twice after the first edit.
    assert apply_edits("a b", [_edit("a", "b"), _edit("b", "c")]) == "b c"


def test_overlapping_edits_are_rejected() -> None:
    error = _rejected("one two three", _edit("one two", "1"), _edit("two three", "2"))
    assert "Edits 1 and 2" in str(error)


def test_every_bad_edit_is_reported_at_once() -> None:
    error = _rejected(
        SOURCE,
        _edit("missing one", "x"),
        _edit("def add(a, b):", "def add(b, a):"),
        _edit("return a", "return b"),
    )
    assert "Edit 1" in str(error)
    assert "Edit 2" not in str(error)
    assert "Edit 3" in str(error)


@pytest.mark.parametrize("edits", [[], [_edit("def add", "def add")]])
def test_edits_that_change_nothing_are_rejected(edits: list[TextEdit]) -> None:
    assert _rejected(SOURCE, *edits).kind == "no_change"


def test_edits_that_cancel_out_are_rejected() -> None:
    error = _rejected("ab", _edit("a", "ab"), _edit("b", ""))
    assert error.kind == "no_change"


@pytest.mark.parametrize("prefix", ["L1|", "  L1|", "1|", "7|"])
def test_line_numbers_in_old_text_are_explained(prefix: str) -> None:
    error = _rejected(SOURCE, _edit(f"{prefix}def add(a, b):", "def plus(a, b):"))
    assert "line-number prefixes" in str(error)


@pytest.mark.parametrize(
    "new_text",
    [
        "L1|def plus(a, b):",
        "def plus(a, b):\nL2|    # sum",
        "1|def plus(a, b):",
        "1|def plus(a, b):\n    pass",
    ],
)
def test_line_numbers_can_not_reach_the_file(new_text: str) -> None:
    error = _rejected(SOURCE, _edit("def add(a, b):", new_text))
    assert error.kind == "edit_did_not_match"
    assert "new_text contains line-number prefixes" in str(error)


def test_empty_old_text_is_rejected_unless_the_file_is_empty() -> None:
    assert "old_text is empty" in str(_rejected(SOURCE, _edit("", "x = 1\n")))
    assert apply_edits("", [_edit("", "x = 1\n")]) == "x = 1\n"


def test_windows_line_endings_are_preserved() -> None:
    result = apply_edits("a = 1\r\nb = 2\r\n", [_edit("a = 1\nb = 2", "a = 1\nb = 3")])
    assert result == "a = 1\r\nb = 3\r\n"


def test_a_real_prefix_elsewhere_does_not_disable_the_check() -> None:
    source = 'D = """\nL1|x\n"""\nfoo()\n'
    assert "L5|" in str(_rejected(source, _edit("foo()", "L5|bar()")))


@pytest.mark.parametrize(
    ("content", "old_text", "new_text"),
    [
        ("1|foo\n2|bar\n3|baz\n", "2|bar", "2|qux"),
        ("L1|foo\nL2|bar\n", "L2|bar", "L2|qux"),
        ("x = (\n    1\n)\n", "    1\n", "    1|2\n"),
        ("f(\n4  # m\n)\n", "4  # m", "4|1  # m"),
    ],
)
def test_real_content_that_looks_like_a_prefix_is_editable(
    content: str, old_text: str, new_text: str
) -> None:
    result = apply_edits(content, [_edit(old_text, new_text)])
    assert result == content.replace(old_text, new_text)


def test_mixed_line_endings_match_as_shown_and_stay_as_they_were() -> None:
    source = "import os\r\ndef f():\r\n    return 1\r\n# lf\nx = 1\r"
    edits = [
        _edit("def f():\n    return 1\n# lf", "def f():\n    y = 2\n    return y\n# lf"),
        _edit("x = 1", "x = 2"),
    ]
    assert apply_edits(source, edits) == (
        "import os\r\ndef f():\r\n    y = 2\r\n    return y\r\n# lf\nx = 2\r"
    )


def test_a_missing_final_newline_does_not_block_the_last_line() -> None:
    assert apply_edits("a = 1\nx = 1", [_edit("x = 1\n", "x = 2\n")]) == "a = 1\nx = 2"


def test_text_that_can_not_be_saved_is_rejected() -> None:
    with pytest.raises(EditRejected, match="UTF-8"):
        build_new_content("a.txt", "a b\n", [_edit("a", "\ud83d")])


def test_many_matches_in_a_large_file_are_reported_quickly() -> None:
    started = time.monotonic()
    error = _rejected("x = 1  \n" * 120_000, _edit("x = 1  ", "x = 2"))
    assert "lines 1, 2, 3, 4, 5, ..." in str(error)
    assert time.monotonic() - started < 5


def test_the_excerpt_of_a_long_block_shows_the_mistake() -> None:
    lines = [f"value_{number} = {number}" for number in range(100)]
    wrong = [*lines[10:70], "value_70 = 71"]
    error = _rejected("\n".join(lines), _edit("\n".join(wrong), "x"))
    assert "value_70 = 70" in str(error)


def test_code_too_deep_for_the_parser_is_not_called_a_syntax_error() -> None:
    source = "A = " + "-" * 100_000 + "1\nB = 1\n"
    assert "B = 2" in build_new_content("a.py", source, [_edit("B = 1", "B = 2")])


def test_a_new_invalid_escape_is_located_correctly() -> None:
    source = 'A = 1\nB = "\\W"\n'
    with pytest.raises(EditRejected, match="at line 1"):
        build_new_content("a.py", source, [_edit("A = 1", 'A = "\\W"')])


def test_mixed_line_endings_outside_the_edit_are_untouched() -> None:
    assert apply_edits("a\r\nb\nc\n", [_edit("c", "d")]) == "a\r\nb\nd\n"


def test_syntax_error_is_rejected_with_its_line() -> None:
    with pytest.raises(EditRejected) as caught:
        build_new_content("calc.py", SOURCE, [_edit("def name():", "def name(:")])
    assert caught.value.kind == "syntax_error"
    assert "line 9" in str(caught.value)
    assert "def name(:" in str(caught.value)


def test_a_new_invalid_escape_is_rejected_but_an_old_one_is_not() -> None:
    old = 'A = "\\W"\nB = 1\n'
    assert "B = 2" in build_new_content("calc.py", old, [_edit("B = 1", "B = 2")])
    with pytest.raises(EditRejected, match="invalid escape|not .*valid") as caught:
        build_new_content("calc.py", old, [_edit("B = 1", 'B = "\\S"')])
    assert caught.value.kind == "syntax_error"


def test_a_python_file_with_a_byte_order_mark_is_accepted() -> None:
    assert (
        build_new_content("calc.py", "\ufeffA = 1\n", [_edit("A = 1", "A = 2")])
        == "\ufeffA = 2\n"
    )


def test_other_file_types_are_not_parsed_as_python() -> None:
    assert build_new_content("a.cfg", "x = (\n", [_edit("x", "y")]) == "y = (\n"
