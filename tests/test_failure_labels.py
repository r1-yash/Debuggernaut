"""Tests for the recorded reason why a run failed."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from swe_agent.agent.diagnose import Diagnosis
from swe_agent.agent.executor import TestOutcome as Outcome
from swe_agent.agent.fixer import FixResult, ProposalResponse
from swe_agent.agent.loop import Attempt, GuardEvent, LoopResult, ProposalFailure
from swe_agent.benchmark.reporting import failure_label
from swe_agent.llm import LLMCall


def _attempt(reason: str | None = None, file_path: str = "calc.py") -> Attempt:
    return Attempt(
        fix_result=FixResult(
            file_path=file_path, original_content="a", new_content="b", reasoning="r"
        ),
        outcome=Outcome(passed=False, return_code=1, stdout="", stderr=""),
        diagnosis=Diagnosis(reason=reason, explanation="e") if reason else None,
    )


def _loop(*attempts: Attempt, **fields) -> LoopResult:
    return LoopResult(
        succeeded=False, final_attempt=None, attempts=list(attempts), **fields
    )


def _failure(kind: str, attempt: int = 1) -> ProposalFailure:
    return ProposalFailure(
        attempt=attempt,
        proposal_attempts=[ProposalResponse(attempt=1, valid=False, error_kind=kind)],
    )


@pytest.mark.parametrize(
    ("kind", "label"),
    [
        ("bad_reply", "bad_reply"),
        ("no_change", "bad_reply"),
        ("output_cut_off", "output_cut_off"),
        ("edit_did_not_match", "edit_did_not_match"),
        ("syntax_error", "syntax_error"),
    ],
)
def test_the_last_unusable_proposal_names_the_failure(kind: str, label: str) -> None:
    loop = _loop(proposal_failures=[_failure("bad_reply"), _failure(kind)])
    assert failure_label("failed", "agent", loop) == (label, "proposal_error")


def test_a_recovered_proposal_failure_is_not_the_cause() -> None:
    loop = _loop(_attempt(), proposal_failures=[_failure("syntax_error")])
    assert failure_label("failed", "agent", loop) == ("wrong_fix", "tests_failed")


@pytest.mark.parametrize(
    ("attempts", "expected"),
    [
        ([_attempt("wrong_file")], ("wrong_file", "diagnosis")),
        ([_attempt("wrong_fix"), _attempt()], ("wrong_fix", "earlier_diagnosis")),
        ([_attempt("wrong_file", "other.py"), _attempt()], ("wrong_fix", "tests_failed")),
        ([_attempt("unknown")], ("wrong_fix", "tests_failed")),
    ],
)
def test_failed_attempts_use_the_diagnosis_of_the_same_file(attempts, expected) -> None:
    assert failure_label("failed", "agent", _loop(*attempts)) == expected


def test_repeatedly_rejected_paths_are_a_wrong_file() -> None:
    event = GuardEvent(attempt=1, file_path="x.py", kind="nonexistent_path", reason="r")
    loop = _loop(guard_events=[event] * 3)
    assert failure_label("failed", "agent", loop) == ("wrong_file", "rejected_paths")


def test_rejected_paths_win_over_an_earlier_edit_failure() -> None:
    event = GuardEvent(attempt=1, file_path="x.py", kind="test_file", reason="r")
    loop = _loop(
        guard_events=[event] * 3, proposal_failures=[_failure("edit_did_not_match")]
    )
    assert failure_label("failed", "agent", loop) == ("wrong_file", "rejected_paths")


@pytest.mark.parametrize(
    ("finish_reason", "label"), [("stop", "bad_reply"), ("length", "output_cut_off")]
)
def test_an_exploration_without_an_answer_is_the_cause(finish_reason, label) -> None:
    call = LLMCall(
        provider="p", model="m", attempt=2, call_number=1, purpose="exploration",
        timestamp=datetime.now(UTC), success=True, finish_reason=finish_reason,
    )
    loop = _loop(
        _attempt("wrong_fix"),
        proposal_failures=[ProposalFailure(attempt=2)],
        llm_calls=[call],
    )
    assert failure_label("failed", "agent", loop) == (label, "run_status")


def test_run_status_decides_the_remaining_labels() -> None:
    assert failure_label("success", None, _loop()) == (None, None)
    assert failure_label("failed", "agent", _loop()) == ("bad_reply", "run_status")
    assert failure_label("context_too_large", "agent", _loop(_attempt())) == (
        "context_too_large", "run_status",
    )
    for status in ("could_not_install", "provider_unavailable", "errored"):
        assert failure_label(status, "infrastructure", _loop(_attempt())) == (
            "infrastructure", "run_status",
        )
