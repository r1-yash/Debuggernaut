"""Tests for reading model replies and for what the model is sent."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from google.genai import types
from pydantic import BaseModel

from swe_agent.agent.structured import parse_structured_response, reply_json
from swe_agent.llm import (
    DEFAULT_TOKENHARBOR_MODEL,
    TokenHarborProvider,
    UsageTracker,
    _tool_result_text,
    finish_reason,
    reply_was_cut_off,
    usage_run,
)


class _Answer(BaseModel):
    name: str
    value: int


def _parse(text: str) -> _Answer:
    return parse_structured_response(SimpleNamespace(text=text), _Answer)


ANSWER = '{"name": "a", "value": 1}'


@pytest.mark.parametrize(
    "text",
    [ANSWER, f"```json\n{ANSWER}\n```\n", f"Here it is: {ANSWER} Done.", f"[{ANSWER}]"],
)
def test_json_is_found_inside_fences_and_prose(text: str) -> None:
    assert _parse(text) == _Answer(name="a", value=1)
    assert reply_json(text) == json.loads(ANSWER)


def test_the_last_fitting_object_in_a_reply_is_the_answer() -> None:
    final = '{"name": "b", "value": 2}'
    text = "{ " * 60 + f"Draft: {ANSWER} That is wrong. Final: {final}"
    assert _parse(text) == _Answer(name="b", value=2)


@pytest.mark.parametrize(
    "text",
    ['```\n{"name": "\\ud800", "value": 1}\n```', '{"a":' * 100_000, "no json", "{}"],
)
def test_undecodable_replies_are_value_errors(text: str) -> None:
    with pytest.raises(ValueError):
        _parse(text)


def test_errors_describe_the_json_and_not_its_wrapping() -> None:
    with pytest.raises(ValueError, match="value\n  Field required"):
        _parse('```json\n{"name": "a"}\n```')
    with pytest.raises(ValueError, match="EOF while parsing"):
        _parse('```json\n{"name": "a", "val')


@pytest.mark.parametrize(
    ("response", "reason", "cut_off"),
    [
        (SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")]), "length", True),
        (SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop")]), "stop", False),
        (
            SimpleNamespace(
                candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)]
            ),
            "max_tokens",
            True,
        ),
        (SimpleNamespace(choices=[]), None, False),
    ],
)
def test_the_stop_reason_shows_a_cut_off_reply(response, reason, cut_off) -> None:
    assert finish_reason(response) == reason
    assert reply_was_cut_off(response) is cut_off


def test_source_text_is_sent_without_escaping() -> None:
    line = 'PATTERN = re.sub(r"\\W", "_", "é")'
    assert _tool_result_text(line) == line
    assert _tool_result_text([line, line]) == f"{line}\n{line}"
    assert _tool_result_text([]) == "[]"
    assert _tool_result_text({"a": "é"}) == '{"a": "é"}'


@pytest.mark.parametrize(
    ("purpose", "json_mode"),
    [("fix_generation", False), ("fix_generation_repair", False), ("diagnosis", True)],
)
def test_fix_requests_send_the_real_schema_instead_of_json_mode(
    purpose: str, json_mode: bool
) -> None:
    count = SimpleNamespace(tokens=1, method="test", exact=True, reason=None)
    reply = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=ANSWER, tool_calls=None),
                finish_reason="stop",
            )
        ]
    )
    tracker = UsageTracker()
    with (
        patch("openai.OpenAI") as client,
        patch("swe_agent.llm.count_input_tokens", return_value=count),
        usage_run(tracker),
    ):
        create = client.return_value.chat.completions.create
        create.return_value = reply
        provider = TokenHarborProvider(DEFAULT_TOKENHARBOR_MODEL, "secret")
        provider.structured("Return JSON.", "Question", _Answer, purpose)
    request = create.call_args.kwargs
    assert ("response_format" in request) is json_mode
    assert ('"value"' in request["messages"][-1]["content"]) is not json_mode
    assert tracker.calls[0].finish_reason == "stop"
