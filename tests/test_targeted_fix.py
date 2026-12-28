"""Tests for ranged reads and the propose, repair, apply, and revert flow."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from swe_agent.agent.executor import apply_and_test, apply_fix, revert_fix
from swe_agent.agent.fixer import (
    DEFAULT_EDIT_REPAIRS,
    EditsRejectedError,
    ProposalResponse,
    ProposalValidationError,
    propose_fix,
    read_file_lines,
)
from swe_agent.agent.guardrails import RejectedProposalError
from swe_agent.agent.loop import (
    ProposalFailure,
    ResolutionInterrupted,
    _issue_body_with_failed_attempts,
    resolve_issue,
)
from swe_agent.llm import (
    DEFAULT_TOKENHARBOR_MODEL,
    TokenHarborProvider,
    UsageTracker,
    _qwen_tool_schema,
    usage_run,
)
from swe_agent.process import CommandResult


SMALL = "def parse():\n    return None\n"
GOOD_EDIT = {"old_text": "return None", "new_text": "return {}"}


def _large_source() -> str:
    """Return a 45,000+ character module whose bug is in its last function."""
    parts = [
        f'def step_{number}(value):\n    """Return step {number}."""\n'
        f"    return value + {number}\n\n\n"
        for number in range(700)
    ]
    source = "".join(parts) + "def total(a, b):\n    return a - b\n"
    assert len(source) > 45_000
    return source


def _tool_call(name: str, arguments: dict, call_id: str):
    call = SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )
    return call


def _reply(content=None, tool_calls=None, finish="stop", output_tokens=5):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    message.model_dump = lambda exclude_none=True: {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": call.id, "type": "function", "function": vars(call.function)}
            for call in tool_calls or []
        ],
    }
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage={
            "prompt_tokens": 10,
            "completion_tokens": output_tokens,
            "total_tokens": 10 + output_tokens,
        },
    )


def _proposal(*edits: dict, file_path: str = "parser.py") -> str:
    return json.dumps(
        {"file_path": file_path, "edits": list(edits), "reasoning": "Because."}
    )


@pytest.fixture
def provider(monkeypatch):
    """A real Token Harbor adapter whose HTTP client is replaced by a script."""
    count = SimpleNamespace(tokens=10, method="test", exact=True, reason=None)
    monkeypatch.setattr("swe_agent.llm.count_input_tokens", lambda *a, **k: count)
    with patch("openai.OpenAI"):
        result = TokenHarborProvider(
            DEFAULT_TOKENHARBOR_MODEL, "secret", max_input_tokens=120_000,
            max_retries=0,
        )
    result.sent = []

    def script(*replies):
        remaining = list(replies)

        def create(**kwargs):
            result.sent.append({**kwargs, "messages": list(kwargs["messages"])})
            return remaining.pop(0)

        result.client.chat.completions.create = create
        return result

    result.script = script
    return result


# Reading


def test_reads_start_middle_and_end_with_line_numbers(tmp_path: Path) -> None:
    (tmp_path / "f.py").write_text("".join(f"x{n}\n" for n in range(1, 101)))
    read = lambda *lines: read_file_lines(str(tmp_path), "f.py", *lines)

    assert read(1, 2) == (
        "[f.py: lines 1-2 of 100; the file continues at start_line=3]\nL1|x1\nL2|x2"
    )
    assert read(50, 51).endswith("\nL50|x50\nL51|x51")
    assert read(99) == "[f.py: lines 99-100 of 100]\nL99|x99\nL100|x100"
    assert read(99, 5_000) == read(99)
    assert read(None, 1).splitlines()[1:] == ["L1|x1"]


def test_range_past_the_end_names_the_valid_range(tmp_path: Path) -> None:
    (tmp_path / "f.py").write_text("a\nb\n")
    with pytest.raises(ValueError, match="which has 2 lines.*1-2"):
        read_file_lines(str(tmp_path), "f.py", 3)


@pytest.mark.parametrize("lines", [(0, 1), (-1, None), (2, 1), ("x", None), (1.5, None)])
def test_invalid_ranges_are_rejected(tmp_path: Path, lines: tuple) -> None:
    (tmp_path / "f.py").write_text("a\nb\n")
    with pytest.raises(ValueError):
        read_file_lines(str(tmp_path), "f.py", *lines)


def test_ranged_read_blocks_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="within the repository"):
        read_file_lines(str(tmp_path), "../secret.py", 1, 2)


def test_following_the_cut_messages_reads_the_whole_file(tmp_path: Path) -> None:
    source = _large_source()
    (tmp_path / "big.py").write_text(source)
    seen: list[str] = []
    start = 1
    while start is not None:
        output = read_file_lines(
            str(tmp_path), "big.py", start, _max_chars=24_000
        )
        header, body = output.split("\n", 1)
        assert len(body) <= 24_000
        for line in body.split("\n"):
            number, text = line.split("|", 1)
            seen.append(text)
            assert number == f"L{len(seen)}"
        start = (
            int(header.split("start_line=")[1].split(",")[0])
            if "output was cut" in header
            else None
        )
    assert "\n".join(seen) + "\n" == source


def test_a_line_over_the_cap_still_makes_progress(tmp_path: Path) -> None:
    (tmp_path / "f.py").write_text("y" * 500 + "\nend\n")
    output = read_file_lines(str(tmp_path), "f.py", _max_chars=100)
    assert "[line 1 cut: 403 more chars]" in output
    assert "start_line=2, end_line=2" in output


def test_empty_file_is_described(tmp_path: Path) -> None:
    (tmp_path / "f.py").touch()
    assert "empty" in read_file_lines(str(tmp_path), "f.py")


# Proposing


def test_fix_near_the_end_of_a_large_file(tmp_path: Path, provider) -> None:
    source = _large_source()
    (tmp_path / "big.py").write_text(source)
    total = source.count("\n")
    provider.script(
        _reply(tool_calls=[_tool_call("repository_read_file", {"file_path": "big.py"}, "1")]),
        _reply(tool_calls=[_tool_call(
            "repository_read_file",
            {"file_path": "big.py", "start_line": total - 1, "end_line": total},
            "2",
        )]),
        _reply("total subtracts."),
        _reply(_proposal(
            {"old_text": "    return a - b\n", "new_text": "    return a + b\n"},
            file_path="big.py",
        )),
    )
    runner = Mock(return_value=CommandResult(command=["pytest"], return_code=0))

    result = resolve_issue(
        str(tmp_path), "total is wrong", "It subtracts.", ["pytest"], provider,
        test_runner=runner,
    )

    assert result.succeeded
    written = (tmp_path / "big.py").read_text()
    assert written == source.replace("return a - b", "return a + b")
    first_read, second_read = [
        message["content"]
        for message in provider.sent[2]["messages"]
        if message["role"] == "tool"
    ]
    assert "output was cut" in first_read and "return a - b" not in first_read
    assert second_read.endswith(f"L{total}|    return a - b")
    assert result.attempts[0].exploration_steps[1].arguments == {
        "path": "big.py", "start_line": str(total - 1), "end_line": str(total),
    }


def test_source_reaches_the_model_unescaped(tmp_path: Path, provider) -> None:
    line = 'PATTERN = re.sub(r"\\W", "_", "é")'
    (tmp_path / "parser.py").write_text(line + "\n")
    provider.script(
        _reply(tool_calls=[
            _tool_call("repository_read_file", {"file_path": "parser.py"}, "1"),
            _tool_call("repository_search_code", {"query": "PATTERN"}, "2"),
        ]),
        _reply("Found it."),
        _reply(_proposal({"old_text": '"_"', "new_text": '"-"'})),
    )
    propose_fix(str(tmp_path), "Title", "Body", provider)
    contents = [
        message["content"]
        for message in provider.sent[1]["messages"]
        if message["role"] == "tool"
    ]
    assert contents[0].endswith("L1|" + line)
    assert contents[1].endswith("parser.py:1:" + line)


def test_bad_second_edit_leaves_the_file_untouched(tmp_path: Path, provider) -> None:
    target = tmp_path / "parser.py"
    target.write_text(SMALL)
    bad = _reply(_proposal(GOOD_EDIT, {"old_text": "def missing", "new_text": "x"}))
    provider.script(_reply("Found."), *[bad] * (DEFAULT_EDIT_REPAIRS + 1))

    with pytest.raises(EditsRejectedError, match="no file was changed") as caught:
        propose_fix(str(tmp_path), "Title", "Body", provider)

    assert target.read_text() == SMALL
    attempts = caught.value.proposal_attempts
    assert len(attempts) == DEFAULT_EDIT_REPAIRS + 1
    assert {attempt.error_kind for attempt in attempts} == {"edit_did_not_match"}
    assert "Edit 2" in attempts[0].validation_error


def test_syntax_error_is_repaired_without_a_test_attempt(
    tmp_path: Path, provider
) -> None:
    target = tmp_path / "parser.py"
    target.write_text(SMALL)
    provider.script(
        _reply("Found."),
        _reply(_proposal({"old_text": "return None", "new_text": "return {"})),
        _reply(_proposal(GOOD_EDIT)),
    )
    runner = Mock(return_value=CommandResult(command=["pytest"], return_code=0))

    result = resolve_issue(
        str(tmp_path), "Title", "Body", ["pytest"], provider,
        max_attempts=1, test_runner=runner,
    )

    assert result.succeeded
    assert len(result.attempts) == 1
    runner.assert_called_once()
    first, second = result.attempts[0].fix_result.proposal_attempts
    assert (first.valid, first.error_kind) == (False, "syntax_error")
    assert second.valid
    repair = provider.sent[2]["messages"]
    assert any("not valid Python" in str(m["content"]) for m in repair)
    assert target.read_text() == SMALL.replace("None", "{}")


def test_unusable_edits_get_a_fresh_exploration_then_stop(
    tmp_path: Path, provider
) -> None:
    (tmp_path / "parser.py").write_text(SMALL)
    bad = _reply(_proposal({"old_text": "nope nope", "new_text": "x"}))
    rejected = [_reply("Found."), *[bad] * (DEFAULT_EDIT_REPAIRS + 1)]
    provider.script(*rejected, *rejected)
    runner = Mock()

    with pytest.raises(ResolutionInterrupted) as caught:
        resolve_issue(
            str(tmp_path), "Title", "Body", ["pytest"], provider, test_runner=runner
        )

    assert isinstance(caught.value.cause, EditsRejectedError)
    assert len(caught.value.proposal_failures) == 2
    runner.assert_not_called()
    second_exploration = provider.sent[len(rejected)]["messages"][1]["content"]
    assert "could not be applied" in second_exploration


def test_whole_file_replies_are_refused(tmp_path: Path, provider) -> None:
    target = tmp_path / "parser.py"
    target.write_text(SMALL)
    old_format = _reply(json.dumps({
        "file_path": "parser.py", "new_content": "x = 1\n", "reasoning": "r",
    }))
    provider.script(_reply("Found."), *[old_format] * 3)
    with pytest.raises(ProposalValidationError, match="new_content. is not accepted"):
        propose_fix(str(tmp_path), "Title", "Body", provider)
    assert target.read_text() == SMALL


@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```\n", "Here: {} Done.", "[{}]"])
def test_a_rejected_proposal_is_shown_in_full_for_the_repair(
    tmp_path: Path, provider, wrap: str
) -> None:
    (tmp_path / "parser.py").write_text(SMALL)
    big = {"old_text": "return None", "new_text": "return " + "1 + " * 2_000 + "1"}
    bad = _proposal(big, {"old_text": "zzz missing", "new_text": "x"})
    provider.script(
        _reply("Found."),
        _reply(wrap.replace("{}", bad)),
        _reply(_proposal(GOOD_EDIT)),
    )
    result = propose_fix(str(tmp_path), "Title", "Body", provider)
    replayed = [
        json.loads(message["content"])
        for message in provider.sent[2]["messages"]
        if message["role"] == "assistant" and message["content"].startswith("{")
    ]
    assert replayed == [json.loads(bad)]
    assert result.proposal_attempts[0].parsed_proposal == json.loads(bad)


@pytest.mark.parametrize("path", ["../x.py", "/etc/hosts", "a\0b.py", "n" * 5_000])
def test_unusable_paths_are_the_models_mistake(
    tmp_path: Path, provider, path: str
) -> None:
    provider.script(_reply("Found."), _reply(_proposal(GOOD_EDIT, file_path=path)))
    with pytest.raises(RejectedProposalError) as caught:
        propose_fix(str(tmp_path), "Title", "Body", provider)
    assert caught.value.kind == "nonexistent_path"


def test_a_file_that_is_not_utf8_is_rejected_with_a_reason(
    tmp_path: Path, provider
) -> None:
    target = tmp_path / "parser.py"
    target.write_bytes(b"# coding: latin-1\nA = '\xe9'\n")
    bad = _reply(_proposal(GOOD_EDIT))
    provider.script(_reply("Found."), *[bad] * (DEFAULT_EDIT_REPAIRS + 1))
    with pytest.raises(EditsRejectedError, match="not UTF-8"):
        propose_fix(str(tmp_path), "Title", "Body", provider)


# Bad replies


@pytest.mark.parametrize("text", ["   ", "I would change f{"])
def test_a_finished_reply_without_json_is_not_called_cut_off(
    tmp_path: Path, provider, text: str
) -> None:
    (tmp_path / "parser.py").write_text(SMALL)
    provider.script(_reply("Found."), _reply(text), _reply(_proposal(GOOD_EDIT)))
    result = propose_fix(str(tmp_path), "Title", "Body", provider)
    assert result.proposal_attempts[0].error_kind == "bad_reply"


def test_edit_feedback_names_the_file_and_expires_after_a_test_run() -> None:
    failure = ProposalFailure(
        attempt=1,
        proposal_attempts=[ProposalResponse(
            attempt=1, valid=False, parsed_proposal={"file_path": "parser.py"},
            validation_error="Edit 1: not found",
        )],
    )
    text = _issue_body_with_failed_attempts("Issue", [], proposal_failures=[failure])
    assert "File: parser.py\nEdit 1: not found" in text
    tested = SimpleNamespace(
        fix_result=SimpleNamespace(file_path="parser.py", reasoning="r"),
        outcome=SimpleNamespace(timed_out=False, stdout="", stderr=""),
    )
    text = _issue_body_with_failed_attempts(
        "Issue", [tested], proposal_failures=[failure]
    )
    assert "could not be applied" not in text


def test_fix_requests_send_the_schema_instead_of_json_mode(
    tmp_path: Path, provider
) -> None:
    (tmp_path / "parser.py").write_text(SMALL)
    provider.script(
        _reply("Found."),
        _reply('{"type": "json_object"}'),
        _reply("```json\n" + _proposal(GOOD_EDIT) + "\n```"),
    )
    result = propose_fix(str(tmp_path), "Title", "Body", provider)

    assert result.new_content == SMALL.replace("None", "{}")
    for request in provider.sent[1:]:
        assert "response_format" not in request
        assert '"old_text"' in request["messages"][-1]["content"]
    first = result.proposal_attempts[0]
    assert first.error_kind == "bad_reply"
    assert "repeated the response-format setting" in first.validation_error
    # The echoed answer is described, not replayed as the model's own turn.
    assert {"role": "assistant", "content": '{"type": "json_object"}'} not in (
        provider.sent[2]["messages"]
    )


@pytest.mark.parametrize(
    ("content", "finish"),
    [(None, "length"), ('{"file_path": "parser.py", "edits": [{"old', "length"),
     ('```json\n{"file_path": "parser.py", "edits": [{"old_text": "a"', "stop")],
)
def test_cut_off_replies_are_reported_clearly(
    tmp_path: Path, provider, content, finish
) -> None:
    (tmp_path / "parser.py").write_text(SMALL)
    provider.script(
        _reply("Found."),
        _reply(content, finish=finish, output_tokens=32_000),
        _reply(_proposal(GOOD_EDIT)),
    )
    tracker = UsageTracker()
    with usage_run(tracker):
        result = propose_fix(str(tmp_path), "Title", "Body", provider)
    first = result.proposal_attempts[0]
    assert first.error_kind == "output_cut_off"
    assert "cut off after 32000 output tokens" in first.validation_error
    assert "much shorter reply" in str(provider.sent[2]["messages"])
    assert tracker.calls[1].finish_reason == finish


def test_missing_fields_are_named(tmp_path: Path, provider) -> None:
    (tmp_path / "parser.py").write_text(SMALL)
    provider.script(
        _reply("Found."),
        _reply('{"file_path": "parser.py"}'),
        _reply(_proposal(GOOD_EDIT)),
    )
    propose_fix(str(tmp_path), "Title", "Body", provider)
    request = str(provider.sent[2]["messages"])
    assert "edits: Field required" in request
    assert "only these keys: file_path" in request


def test_read_tool_schemas_offer_optional_ranges(tmp_path: Path) -> None:
    from google import genai
    from google.genai import types

    captured = {}

    class Recorder:
        def create(self, *, model, config):
            captured["read"] = config.tools[0]
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        propose_fix(str(tmp_path), "T", "B", SimpleNamespace(chats=Recorder()))
    tool = captured["read"]

    openai_schema = _qwen_tool_schema(tool)["function"]["parameters"]
    assert openai_schema["required"] == ["file_path"]
    assert set(openai_schema["properties"]) == {"file_path", "start_line", "end_line"}
    client = genai.Client(api_key="unused")
    gemini = types.FunctionDeclaration.from_callable(
        client=client._api_client, callable=tool
    )
    assert gemini.parameters.required == ["file_path"]
    assert gemini.parameters.properties["start_line"].type == types.Type.INTEGER


# Applying and reverting


def test_failed_tests_restore_the_exact_original_bytes(
    tmp_path: Path, provider
) -> None:
    target = tmp_path / "parser.py"
    original = SMALL.replace("\n", "\r\n").encode()
    target.write_bytes(original)
    provider.script(_reply("Found."), _reply(_proposal(GOOD_EDIT)))
    fix = propose_fix(str(tmp_path), "Title", "Body", provider)

    apply_fix(str(tmp_path), fix)
    assert target.read_bytes() == original.replace(b"None", b"{}")
    revert_fix(str(tmp_path), fix)
    assert target.read_bytes() == original

    runner = Mock(return_value=CommandResult(command=["pytest"], return_code=1))
    assert not apply_and_test(
        str(tmp_path), fix, ["pytest"], test_runner=runner
    ).passed
    assert target.read_bytes() == original
