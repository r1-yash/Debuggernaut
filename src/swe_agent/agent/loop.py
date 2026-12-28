"""Propose, test, diagnose, and retry repository fixes with LangGraph."""

from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from swe_agent.agent.diagnose import (
    Diagnosis,
    describe_diagnosis_error,
    diagnose_failure,
)
from swe_agent.agent.executor import (
    DEFAULT_TEST_TIMEOUT_SECONDS,
    TestCommandRunner,
    TestOutcome,
    apply_and_test,
)
from swe_agent.agent.fixer import (
    EditsRejectedError,
    ExplorationStep,
    FixResult,
    ProposalResponse,
    propose_fix,
)
from swe_agent.agent.guardrails import RejectedProposalError
from swe_agent.llm import (
    LLMCall,
    MalformedProviderResponse,
    UsageTracker,
    usage_run,
)


MAX_GUARD_REJECTIONS = 3
# Proposals whose edits stayed unusable after their own repair budget. The
# first one gets a fresh exploration; no test attempt is used up.
_MAX_REJECTED_EDIT_PROPOSALS = 2
_REJECTED_EDIT_REASON_CHARS = 1_000
_FAILED_OUTPUT_TAIL_LINES = 40
_FAILED_OUTPUT_TAIL_CHARS = 4_000


class Attempt(BaseModel):
    """A proposed fix and the outcome of testing it."""
    
    fix_result: FixResult #stores the proposed fix and reasoning
    outcome: TestOutcome
    diagnosis: Diagnosis | None = None #stores the diagnosis of the failed attempt
    diagnosis_error: str | None = None #stores the error message if diagnosis failed
    avoid_file_paths_after: list[str] = [] #in next attempts what files to avoid
    exploration_steps: list[ExplorationStep] = [] #stores the steps taken to explore the fix


class GuardEvent(BaseModel):
    """A proposal rejected before any repository file was modified."""

    attempt: int
    file_path: str #the file path that was rejected
    kind: Literal["test_file", "nonexistent_path", "test_patch_file"]
    reason: str
    proposal_attempts: list[ProposalResponse] = [] #stores the proposal attempts that led to the rejection
    exploration_steps: list[ExplorationStep] = []


class ProposalFailure(BaseModel):
    """llm did not produce a valid proposal for a fix, but did not raise an error."""

    attempt: int
    proposal_attempts: list[ProposalResponse] = []
    exploration_steps: list[ExplorationStep] = []


class LoopResult(BaseModel):
    """The final result and full history of attempts to resolve an issue."""

    succeeded: bool
    final_attempt: Attempt | None
    attempts: list[Attempt]
    llm_calls: list[LLMCall] = []
    guard_events: list[GuardEvent] = []
    proposal_failures: list[ProposalFailure] = []
    exploration_steps: list[ExplorationStep] = []


class ResolutionInterrupted(RuntimeError):
    """Preserve completed loop state when an external operation aborts it."""

    def __init__(
        self,
        cause: Exception,
        attempts: list[Attempt],
        guard_events: list[GuardEvent],
        proposal_failures: list[ProposalFailure] | None = None,
        exploration_steps: list[ExplorationStep] | None = None,
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.attempts = list(attempts)
        self.guard_events = list(guard_events)
        self.proposal_failures = list(proposal_failures or [])
        self.exploration_steps = list(exploration_steps or [])

    def loop_result(self, llm_calls: list[LLMCall]) -> LoopResult:
        return LoopResult(
            succeeded=False,
            final_attempt=self.attempts[-1] if self.attempts else None,
            attempts=self.attempts,
            llm_calls=llm_calls,
            guard_events=self.guard_events,
            proposal_failures=self.proposal_failures,
            exploration_steps=self.exploration_steps,
        )


class _LoopState(TypedDict):
    """Mutable state carried between issue-resolution graph nodes."""

    repo_path: str
    issue_title: str
    issue_body: str
    test_command: list[str]
    client: object
    max_attempts: int
    usage_tracker: UsageTracker
    attempts: list[Attempt]
    avoid_file_paths: list[str]
    proposed_fix: FixResult | None
    exploration_steps: list[ExplorationStep]
    guard_events: list[GuardEvent]
    proposal_failures: list[ProposalFailure]
    protected_paths: list[str]
    test_runner: TestCommandRunner | None
    test_timeout_seconds: float
    succeeded: bool


def _failed_output_tail(output: str) -> str:
    """Return a bounded prior stdout or stderr tail for a retry prompt."""
    lines = output.splitlines()
    tail = "\n".join(lines[-_FAILED_OUTPUT_TAIL_LINES:])
    return tail[-_FAILED_OUTPUT_TAIL_CHARS:] if tail else "(no output)"


def _issue_body_with_failed_attempts(
    issue_body: str,
    attempts: list[Attempt],
    avoid_file_paths: list[str] | None = None,
    guard_events: list[GuardEvent] | None = None,
    proposal_failures: list[ProposalFailure] | None = None,
) -> str:
    """Append prior failure details and file-targeting guidance to an issue."""
    additions: list[str] = []
    if attempts:
        summaries = []
        for number, attempt in enumerate(attempts, start=1):
            outcome = attempt.outcome
            timeout = ""
            if outcome.timed_out:
                seconds = (
                    "an unknown timeout"
                    if outcome.timeout_seconds is None
                    else f"{outcome.timeout_seconds:g} s"
                )
                timeout = f"\nTests timed out after {seconds}."
            summaries.append(
                f"Attempt {number}:\n"
                f"File path: {attempt.fix_result.file_path}\n"
                f"Reasoning: {attempt.fix_result.reasoning}\n"
                f"Test stdout tail:\n{_failed_output_tail(outcome.stdout)}\n"
                f"Test stderr tail:\n{_failed_output_tail(outcome.stderr)}"
                f"{timeout}"
            )
        additions.append(
            "Previous attempted fixes failed. Use their results to choose a "
            "different solution; do not repeat the same approach.\n\n"
            + "\n\n".join(summaries)
        )
    if avoid_file_paths:
        additions.append(
            "Do not target these files again: "
            + ", ".join(avoid_file_paths)
            + ". Explore other relevant files instead."
        )
    if guard_events:
        rejections = []
        for event in guard_events:
            label = {
                "test_file": "is a test file and may not be modified",
                "test_patch_file": "is protected and may not be modified",
            }.get(event.kind, "does not exist in the repository")
            rejections.append(
                f"Proposal for attempt {event.attempt} was rejected: "
                f"{event.file_path} {label}."
            )
        additions.append(
            "Some proposals were rejected before any file was modified; do not "
            "repeat them.\n\n" + "\n".join(rejections)
        )
    # Only failures since the last test run are still news to the model.
    reasons = []
    for failure in proposal_failures or []:
        if failure.attempt <= len(attempts) or not failure.proposal_attempts:
            continue
        last = failure.proposal_attempts[-1]
        proposal = last.parsed_proposal
        path = proposal.get("file_path") if isinstance(proposal, dict) else None
        reasons.append(
            f"File: {path or 'unknown'}\n"
            + (last.validation_error or "unknown reason")[
                :_REJECTED_EDIT_REASON_CHARS
            ]
        )
    if reasons:
        additions.append(
            "Earlier proposed edits could not be applied, so no file was "
            "changed and no test was run. Read the exact lines you want to "
            "change again before proposing edits.\n\n" + "\n\n".join(reasons)
        )
    return issue_body if not additions else f"{issue_body}\n\n" + "\n\n".join(additions)


def _explore_and_propose(
    state: _LoopState,
) -> dict[
    str,
    FixResult
    | list[ExplorationStep]
    | list[GuardEvent]
    | list[ProposalFailure]
    | None,
]:
    """Propose a fix, or record a rejected proposal for a retry."""
    state["usage_tracker"].set_attempt(len(state["attempts"]) + 1)
    exploration_steps: list[ExplorationStep] = []
    try:
        fix_result = propose_fix(
            state["repo_path"],
            state["issue_title"],
            _issue_body_with_failed_attempts(
                state["issue_body"],
                state["attempts"],
                state["avoid_file_paths"],
                state["guard_events"],
                state["proposal_failures"],
            ),
            state["client"],
            test_command=state["test_command"],
            protected_paths=state["protected_paths"],
            exploration_steps=exploration_steps,
        )
    except RejectedProposalError as error:
        recorded_steps = list(exploration_steps) or list(
            getattr(error, "exploration_steps", []) or []
        )
        return {
            "proposed_fix": None,
            "exploration_steps": recorded_steps,
            "guard_events": [
                *state["guard_events"],
                GuardEvent(
                    attempt=len(state["attempts"]) + 1,
                    file_path=error.file_path,
                    kind=error.kind,
                    reason=error.reason,
                    proposal_attempts=list(
                        getattr(error, "proposal_attempts", [])
                    ),
                    exploration_steps=recorded_steps,
                ),
            ],
        }
    except Exception as error:
        proposal_attempts = getattr(error, "proposal_attempts", None)
        recorded_steps = list(exploration_steps) or list(
            getattr(error, "exploration_steps", []) or []
        )
        proposal_failures = list(state["proposal_failures"])
        if (
            (isinstance(proposal_attempts, list) and proposal_attempts)
            or recorded_steps
            or isinstance(error, MalformedProviderResponse)
        ):
            proposal_failures.append(
                ProposalFailure(
                    attempt=len(state["attempts"]) + 1,
                    proposal_attempts=(
                        list(proposal_attempts)
                        if isinstance(proposal_attempts, list)
                        else []
                    ),
                    exploration_steps=recorded_steps,
                )
            )
        if (
            isinstance(error, EditsRejectedError)
            and len(proposal_failures) < _MAX_REJECTED_EDIT_PROPOSALS
        ):
            return {
                "proposed_fix": None,
                "exploration_steps": recorded_steps,
                "proposal_failures": proposal_failures,
            }
        raise ResolutionInterrupted(
            error,
            state["attempts"],
            state["guard_events"],
            proposal_failures=proposal_failures,
            exploration_steps=recorded_steps,
        ) from error
    return {"proposed_fix": fix_result, "exploration_steps": exploration_steps}


def _apply_and_test(state: _LoopState) -> dict[str, list[Attempt] | bool]:
    """Apply the proposed fix, test it, and preserve the resulting attempt."""
    fix_result = state["proposed_fix"]
    if fix_result is None:
        raise ValueError("A proposed fix is required before testing.")
    try:
        outcome = apply_and_test(
            state["repo_path"],
            fix_result,
            state["test_command"],
            protected_paths=state["protected_paths"],
            timeout_seconds=state["test_timeout_seconds"],
            test_runner=state["test_runner"],
        )
    except Exception as error:
        raise ResolutionInterrupted(
            error,
            state["attempts"],
            state["guard_events"],
            proposal_failures=state["proposal_failures"],
            exploration_steps=list(state["exploration_steps"]),
        ) from error
    return {
        "attempts": [
            *state["attempts"],
            Attempt(
                fix_result=fix_result,
                outcome=outcome,
                avoid_file_paths_after=list(state["avoid_file_paths"]),
                exploration_steps=(
                    list(state["exploration_steps"])
                    or list(fix_result.exploration_steps)
                ),
            ),
        ],
        "succeeded": outcome.passed,
    }


def _mark_diagnosis_call_failed(tracker: UsageTracker, attempt: int) -> None:
    """Mark diagnosis calls whose answer was unusable as failed."""
    for call in reversed(tracker.calls):
        if (
            call.purpose in {"diagnosis", "diagnosis_repair"}
            and call.attempt == attempt
        ):
            call.success = False


def _diagnose(state: _LoopState) -> dict[str, list[str] | list[Attempt]]:
    """Diagnose the most recent failed attempt and retain wrong-file targets.

    A diagnosis that fails for any reason is recorded on the attempt and then
    treated as unavailable: the retry keeps the normal failed-test feedback,
    no file joins the avoid list, and the run continues. A reply that stayed
    invalid after one repair attempt degrades to the neutral ``unknown``
    diagnosis instead of a missing one.
    """
    latest_attempt = state["attempts"][-1]
    try:
        diagnosis = diagnose_failure(
            latest_attempt.fix_result, latest_attempt.outcome, state["client"]
        )
    except Exception as error:
        # A reply that parsed but failed validation is recorded as a successful
        # provider call, so correct the call list too.
        _mark_diagnosis_call_failed(state["usage_tracker"], len(state["attempts"]))
        unavailable = getattr(error, "diagnosis", None)
        if not isinstance(unavailable, Diagnosis):
            unavailable = None
        unavailable_attempt = latest_attempt.model_copy(
            update={
                "diagnosis": unavailable,
                "diagnosis_error": describe_diagnosis_error(error),
                "avoid_file_paths_after": list(state["avoid_file_paths"]),
            }
        )
        return {"attempts": [*state["attempts"][:-1], unavailable_attempt]}
    avoid_file_paths = state["avoid_file_paths"]
    if (
        diagnosis.reason == "wrong_file"
        and latest_attempt.fix_result.file_path not in avoid_file_paths
    ):
        avoid_file_paths = [
            *avoid_file_paths, latest_attempt.fix_result.file_path
        ]
    diagnosed_attempt = latest_attempt.model_copy(
        update={
            "diagnosis": diagnosis,
            "avoid_file_paths_after": avoid_file_paths,
        }
    )
    return {
        "attempts": [*state["attempts"][:-1], diagnosed_attempt],
        "avoid_file_paths": avoid_file_paths,
    }


def _after_explore_and_propose(state: _LoopState) -> str:
    """Apply a proposal, retry after a rejection, or stop at the guard cap."""
    if state["proposed_fix"] is not None:
        return "apply"
    if len(state["guard_events"]) >= MAX_GUARD_REJECTIONS:
        return "fail"
    return "retry"


def _after_apply_and_test(state: _LoopState) -> str:
    """Choose whether resolution is complete, exhausted, or needs diagnosis."""
    if state["attempts"][-1].outcome.passed:
        return "passed"
    if len(state["attempts"]) >= state["max_attempts"]:
        return "fail"
    return "diagnose"


def _build_graph() -> StateGraph:
    """Build the state graph used for one issue-resolution run."""
    graph = StateGraph(_LoopState)
    graph.add_node("explore_and_propose", _explore_and_propose)
    graph.add_node("apply_and_test", _apply_and_test)
    graph.add_node("diagnose", _diagnose)
    graph.add_edge(START, "explore_and_propose")
    graph.add_conditional_edges(
        "explore_and_propose",
        _after_explore_and_propose,
        {"apply": "apply_and_test", "retry": "explore_and_propose", "fail": END},
    )
    graph.add_conditional_edges(
        "apply_and_test",
        _after_apply_and_test,
        {"passed": END, "fail": END, "diagnose": "diagnose"},
    )
    graph.add_edge("diagnose", "explore_and_propose")
    return graph


def resolve_issue(
    repo_path: str,
    issue_title: str,
    issue_body: str,
    test_command: list[str],
    client: object,
    max_attempts: int = 3,
    usage_tracker: UsageTracker | None = None,
    protected_paths: list[str] | None = None,
    test_runner: TestCommandRunner | None = None,
    test_timeout_seconds: float = DEFAULT_TEST_TIMEOUT_SECONDS,
) -> LoopResult:
    """Resolve an issue through a LangGraph proposal, test, and diagnosis loop."""
    if max_attempts < 1:
        raise ValueError("Maximum attempts must be at least 1.")
    if test_timeout_seconds <= 0:
        raise ValueError("test_timeout_seconds must be positive.")

    tracker = usage_tracker or UsageTracker()
    with usage_run(tracker):
        final_state = _build_graph().compile().invoke(
            {
                "repo_path": repo_path,
                "issue_title": issue_title,
                "issue_body": issue_body,
                "test_command": test_command,
                "client": client,
                "max_attempts": max_attempts,
                "usage_tracker": tracker,
                "attempts": [],
                "avoid_file_paths": [],
                "proposed_fix": None,
                "exploration_steps": [],
                "guard_events": [],
                "proposal_failures": [],
                "protected_paths": protected_paths or [],
                "test_runner": test_runner,
                "test_timeout_seconds": test_timeout_seconds,
                "succeeded": False,
            }
        )
    attempts = final_state["attempts"]
    return LoopResult(
        succeeded=final_state["succeeded"],
        final_attempt=attempts[-1] if attempts else None,
        attempts=attempts,
        llm_calls=tracker.calls,
        guard_events=final_state["guard_events"],
        proposal_failures=final_state["proposal_failures"],
    )
