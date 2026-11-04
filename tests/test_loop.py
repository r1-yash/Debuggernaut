import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swe_agent.agent.diagnose import Diagnosis
from swe_agent.agent.executor import TestOutcome
from swe_agent.agent.fixer import (
    ExplorationStep,
    FixResult,
    ProposalResponse,
    ProposalValidationError,
)
from swe_agent.agent.guardrails import RejectedProposalError
from swe_agent.agent.loop import (
    Attempt,
    ResolutionInterrupted,
    _issue_body_with_failed_attempts,
    resolve_issue,
)
from swe_agent.llm import ProviderUnavailable, UsageTracker, _record


class LoopTests(unittest.TestCase):
    def _fix_result(self, number: int) -> FixResult:
        return FixResult(
            file_path=f"module_{number}.py",
            original_content="original\n",
            new_content="fixed\n",
            reasoning=f"Fix approach {number}.",
        )

    def _test_outcome(self, passed: bool, number: int) -> TestOutcome:
        return TestOutcome(
            passed=passed,
            return_code=0 if passed else 1,
            stdout=f"stdout {number}",
            stderr="" if passed else f"stderr {number}",
        )

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_succeeds_on_first_attempt(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        fix_result = self._fix_result(1)
        propose.return_value = fix_result
        apply_and_test.return_value = self._test_outcome(True, 1)
        client = Mock()

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], client
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(result.final_attempt.fix_result, fix_result)
        self.assertEqual(len(result.attempts), 1)
        propose.assert_called_once_with(
            "repository", "Broken parser", "Details", client,
            test_command=["pytest"], protected_paths=[], exploration_steps=[],
        )
        apply_and_test.assert_called_once_with(
            "repository",
            fix_result,
            ["pytest"],
            protected_paths=[],
            timeout_seconds=120.0,
            test_runner=None,
        )
        diagnose.assert_not_called()

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_succeeds_after_wrong_fix_diagnosis(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        first_fix = self._fix_result(1)
        second_fix = self._fix_result(2)
        propose.side_effect = [first_fix, second_fix]
        apply_and_test.side_effect = [
            self._test_outcome(False, 1),
            self._test_outcome(True, 2),
        ]
        diagnose.return_value = Diagnosis(reason="wrong_fix", explanation="Bad logic.")

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock()
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(result.final_attempt.fix_result, second_fix)
        self.assertEqual(len(result.attempts), 2)
        diagnose.assert_called_once()
        retry_body = propose.call_args_list[1].args[2]
        self.assertIn("do not repeat the same approach", retry_body)
        self.assertIn(first_fix.file_path, retry_body)
        self.assertNotIn("Do not target these files again", retry_body)

    @patch("swe_agent.agent.diagnose.coerce_provider")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_retries_after_timeout_with_explicit_prompt_and_empty_tail(
        self,
        propose: Mock,
        apply_and_test: Mock,
        coerce_provider: Mock,
    ) -> None:
        timeout_outcome = TestOutcome(
            passed=False,
            return_code=-1,
            stdout="",
            stderr="",
            timed_out=True,
            timeout_seconds=120.0,
        )
        propose.side_effect = [self._fix_result(1), self._fix_result(2)]
        apply_and_test.side_effect = [
            timeout_outcome,
            self._test_outcome(True, 2),
        ]
        captured: dict[str, str] = {}

        class FakeProvider:
            def structured(
                self,
                _system_instruction: str,
                prompt: str,
                _schema: object,
                _purpose: str,
            ) -> object:
                captured["prompt"] = prompt
                return SimpleNamespace(
                    parsed={
                        "reason": "wrong_fix",
                        "explanation": "The timeout suggests a hang.",
                    }
                )

        coerce_provider.return_value = FakeProvider()

        result = resolve_issue(
            "repository",
            "Broken parser",
            "Details",
            ["pytest"],
            Mock(),
            test_timeout_seconds=120.0,
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(apply_and_test.call_count, 2)
        self.assertIn("tests timed out after 120 s", captured["prompt"])
        self.assertIn("Test output tail:", captured["prompt"])
        self.assertIn("(no output)", captured["prompt"])

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_wrong_file_diagnosis_avoids_target_on_next_proposal(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        first_fix = self._fix_result(1)
        second_fix = self._fix_result(2)
        propose.side_effect = [first_fix, second_fix]
        apply_and_test.side_effect = [
            self._test_outcome(False, 1),
            self._test_outcome(True, 2),
        ]
        diagnose.return_value = Diagnosis(
            reason="wrong_file", explanation="The bug is not in module_1.py."
        )

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock()
        )

        self.assertTrue(result.succeeded)
        retry_body = propose.call_args_list[1].args[2]
        self.assertIn("Do not target these files again", retry_body)
        self.assertIn(first_fix.file_path, retry_body)

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_exhausts_max_attempts_without_success(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        fixes = [self._fix_result(1), self._fix_result(2)]
        propose.side_effect = fixes
        apply_and_test.side_effect = [
            self._test_outcome(False, 1),
            self._test_outcome(False, 2),
        ]
        diagnose.return_value = Diagnosis(reason="wrong_fix", explanation="Still wrong.")

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock(), max_attempts=2
        )

        self.assertFalse(result.succeeded)
        self.assertEqual(result.final_attempt.fix_result, fixes[-1])
        self.assertEqual(len(result.attempts), 2)
        self.assertEqual(propose.call_count, 2)
        self.assertEqual(apply_and_test.call_count, 2)
        diagnose.assert_called_once()

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_provider_rejected_diagnosis_does_not_interrupt(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock,
    ) -> None:
        first_fix = self._fix_result(1)
        second_fix = self._fix_result(2)
        propose.side_effect = [first_fix, second_fix]
        apply_and_test.side_effect = [
            self._test_outcome(False, 1),
            self._test_outcome(True, 2),
        ]
        rejection = ProviderUnavailable("Provider rejected the diagnosis request.")
        rejection.status_code = 403
        rejection.provider_body = '{"error": {"message": "diagnosis schema unsupported"}}'
        diagnose.side_effect = rejection

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock()
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(len(result.attempts), 2)
        first_attempt = result.attempts[0]
        self.assertIsNone(first_attempt.diagnosis)
        self.assertIn("ProviderUnavailable (HTTP 403)", first_attempt.diagnosis_error)
        self.assertIn("diagnosis schema unsupported", first_attempt.diagnosis_error)
        self.assertEqual(first_attempt.avoid_file_paths_after, [])
        retry_body = propose.call_args_list[1].args[2]
        self.assertIn("do not repeat the same approach", retry_body)
        self.assertNotIn("Do not target these files again", retry_body)
        self.assertEqual(diagnose.call_count, 1)

    @patch("swe_agent.agent.diagnose.coerce_provider")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_malformed_diagnosis_reply_is_recorded_and_retried(
        self, propose: Mock, apply_and_test: Mock, coerce_provider: Mock,
    ) -> None:
        first_fix = self._fix_result(1)
        second_fix = self._fix_result(2)
        propose.side_effect = [first_fix, second_fix]
        apply_and_test.side_effect = [
            self._test_outcome(False, 1),
            self._test_outcome(True, 2),
        ]

        class FakeProvider:
            def structured(
                self,
                _system_instruction: str,
                _prompt: str,
                _schema: object,
                purpose: str,
            ) -> object:
                # The provider answered, but the answer fails the schema.
                _record(
                    "fake", "model", purpose, success=True, latency_seconds=0.0
                )
                return SimpleNamespace(parsed={"reason": "maybe"})

        coerce_provider.return_value = FakeProvider()
        tracker = UsageTracker()

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock(),
            usage_tracker=tracker,
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(len(result.attempts), 2)
        first_attempt = result.attempts[0]
        self.assertIsNotNone(first_attempt.diagnosis)
        self.assertEqual(first_attempt.diagnosis.reason, "unknown")
        self.assertIn("one repair attempt", first_attempt.diagnosis_error)
        self.assertEqual(first_attempt.avoid_file_paths_after, [])
        self.assertEqual(apply_and_test.call_count, 2)
        self.assertEqual(len(tracker.calls), 2)
        self.assertEqual(
            [call.purpose for call in tracker.calls],
            ["diagnosis", "diagnosis_repair"],
        )
        self.assertTrue(all(not call.success for call in tracker.calls))
        self.assertEqual(result.llm_calls, tracker.calls)
        self.assertIn(
            "do not repeat the same approach", propose.call_args_list[1].args[2]
        )

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_exhausted_attempts_after_diagnosis_failures_stay_a_normal_failure(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock,
    ) -> None:
        propose.side_effect = [self._fix_result(1), self._fix_result(2)]
        apply_and_test.side_effect = [
            self._test_outcome(False, 1),
            self._test_outcome(False, 2),
        ]
        diagnose.side_effect = ValueError("Diagnosis reply was malformed.")

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock(),
            max_attempts=2,
        )

        self.assertFalse(result.succeeded)
        self.assertEqual(len(result.attempts), 2)
        self.assertTrue(all(a.diagnosis is None for a in result.attempts))
        self.assertIn("ValueError", result.attempts[0].diagnosis_error)
        # The final attempt exhausts the budget without a diagnosis call.
        self.assertIsNone(result.attempts[1].diagnosis_error)
        self.assertEqual(propose.call_count, 2)

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_exploration_interruption_still_retains_completed_attempts(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock,
    ) -> None:
        fix = self._fix_result(1)
        propose.side_effect = [fix, ProviderUnavailable("rate limited")]
        apply_and_test.return_value = self._test_outcome(False, 1)
        diagnose.return_value = Diagnosis(reason="wrong_fix", explanation="Wrong.")

        with self.assertRaises(ResolutionInterrupted) as raised:
            resolve_issue("repository", "Broken parser", "Details", ["pytest"], Mock())

        partial = raised.exception.loop_result([])
        self.assertEqual(partial.attempts[0].fix_result, fix)
        self.assertEqual(partial.final_attempt, partial.attempts[0])

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_exhausted_invalid_proposal_preserves_attempts_in_interruption(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock,
    ) -> None:
        invalid = ProposalResponse(
            attempt=1,
            valid=False,
            raw_response='{"file_path": "parser.py", "new_content": null}',
            parsed_proposal={"file_path": "parser.py", "new_content": None},
            validation_error="new_content: Input should be a valid string",
        )
        step = ExplorationStep(
            tool="read_file",
            arguments={"path": "parser.py"},
            ok=True,
            result_size=9,
            result_unit="characters",
        )
        error = ProposalValidationError(
            "Fix proposal failed schema validation after 3 attempt(s).",
            [invalid],
            exploration_steps=[step],
        )
        propose.side_effect = error

        with self.assertRaises(ResolutionInterrupted) as raised:
            resolve_issue(
                "repository", "Broken parser", "Details", ["pytest"], Mock()
            )

        self.assertIs(raised.exception.cause, error)
        partial = raised.exception.loop_result([])
        self.assertEqual(len(partial.proposal_failures), 1)
        failure = partial.proposal_failures[0]
        self.assertEqual(failure.attempt, 1)
        self.assertEqual(failure.exploration_steps, [step])
        self.assertEqual(len(failure.proposal_attempts), 1)
        self.assertFalse(failure.proposal_attempts[0].valid)
        self.assertEqual(
            failure.proposal_attempts[0].raw_response, invalid.raw_response
        )
        apply_and_test.assert_not_called()
        diagnose.assert_not_called()

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_invalid_proposal_failure_preserves_exploration(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock,
    ) -> None:
        invalid = ProposalResponse(
            attempt=1,
            valid=False,
            raw_response='{"file_path": "parser.py", "new_content": null}',
            validation_error="new_content: Input should be a valid string",
        )
        error = ProposalValidationError(
            "Fix proposal failed schema validation after 3 attempt(s).",
            [invalid],
        )
        steps = [
            ExplorationStep(
                tool="read_file",
                arguments={"path": "parser.py"},
                ok=True,
                result_size=9,
                result_unit="characters",
            ),
            ExplorationStep(
                tool="search_code",
                arguments={"query": "def parse"},
                ok=False,
                result_size=0,
                result_unit="lines",
                error="Code search failed.",
            ),
        ]

        def propose_with_steps(
            repo_path: str,
            issue_title: str,
            issue_body: str,
            client: object,
            *,
            test_command: list[str] | None = None,
            protected_paths: list[str] | None = None,
            exploration_steps: list[ExplorationStep],
        ) -> FixResult:
            exploration_steps.extend(steps)
            raise error

        propose.side_effect = propose_with_steps

        with self.assertRaises(ResolutionInterrupted) as raised:
            resolve_issue(
                "repository", "Broken parser", "Details", ["pytest"], Mock()
            )

        partial = raised.exception.loop_result([])
        self.assertEqual(partial.exploration_steps, steps)
        self.assertEqual(len(partial.proposal_failures), 1)
        failure = partial.proposal_failures[0]
        self.assertEqual(failure.exploration_steps, steps)
        self.assertEqual(
            [step.tool for step in failure.exploration_steps],
            ["read_file", "search_code"],
        )
        self.assertEqual(
            failure.exploration_steps[1].arguments, {"query": "def parse"}
        )
        self.assertFalse(failure.exploration_steps[1].ok)
        self.assertEqual(len(failure.proposal_attempts), 1)

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_interruption_before_a_valid_proposal_preserves_exploration(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock,
    ) -> None:
        step = ExplorationStep(
            tool="list_directory",
            arguments={"dir_path": "."},
            ok=True,
            result_size=4,
            result_unit="entries",
        )

        def propose_with_steps(
            repo_path: str,
            issue_title: str,
            issue_body: str,
            client: object,
            *,
            test_command: list[str] | None = None,
            protected_paths: list[str] | None = None,
            exploration_steps: list[ExplorationStep],
        ) -> FixResult:
            exploration_steps.append(step)
            raise ProviderUnavailable("rate limited")

        propose.side_effect = propose_with_steps

        with self.assertRaises(ResolutionInterrupted) as raised:
            resolve_issue(
                "repository", "Broken parser", "Details", ["pytest"], Mock()
            )

        partial = raised.exception.loop_result([])
        self.assertEqual(partial.exploration_steps, [step])
        self.assertEqual(len(partial.proposal_failures), 1)
        failure = partial.proposal_failures[0]
        self.assertEqual(failure.exploration_steps, [step])
        self.assertEqual(failure.proposal_attempts, [])
        apply_and_test.assert_not_called()
        diagnose.assert_not_called()

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_exploration_from_separate_attempts_stays_separated(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock,
    ) -> None:
        rejected_step = ExplorationStep(
            tool="read_file",
            arguments={"path": "tests/test_parser.py"},
            ok=True,
            result_size=20,
            result_unit="characters",
        )
        successful_step = ExplorationStep(
            tool="search_code",
            arguments={"query": "def parse"},
            ok=True,
            result_size=1,
            result_unit="lines",
        )
        fix_result = self._fix_result(1)
        calls = 0

        def propose_with_steps(
            repo_path: str,
            issue_title: str,
            issue_body: str,
            client: object,
            *,
            test_command: list[str] | None = None,
            protected_paths: list[str] | None = None,
            exploration_steps: list[ExplorationStep],
        ) -> FixResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                exploration_steps.append(rejected_step)
                raise RejectedProposalError(
                    "tests/test_parser.py",
                    "test_file",
                    "Test files are protected.",
                )
            exploration_steps.append(successful_step)
            return fix_result

        propose.side_effect = propose_with_steps
        apply_and_test.return_value = self._test_outcome(True, 1)

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock()
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(len(result.guard_events), 1)
        self.assertEqual(
            result.guard_events[0].exploration_steps, [rejected_step]
        )
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(
            result.attempts[0].exploration_steps, [successful_step]
        )

    def test_retry_prompt_caps_output_and_keeps_empty_timeout_evidence(self) -> None:
        outcome = TestOutcome(
            passed=False, return_code=-1, stdout="\n".join(
                f"line {number}" for number in range(100)
            ), stderr="x" * 5_000, timed_out=True, timeout_seconds=12.0,
        )
        attempt = Attempt(fix_result=self._fix_result(1), outcome=outcome)
        prompt = _issue_body_with_failed_attempts("Issue", [attempt])

        self.assertIn("line 99", prompt)
        self.assertNotIn("line 0", prompt)
        self.assertNotIn("x" * 4_001, prompt)
        self.assertIn("Tests timed out after 12 s.", prompt)
        empty_timeout = attempt.model_copy(update={
            "outcome": outcome.model_copy(update={"stdout": "", "stderr": ""}),
        })
        self.assertIn("(no output)", _issue_body_with_failed_attempts("Issue", [empty_timeout]))

    def test_rejects_max_attempts_less_than_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 1"):
            resolve_issue(
                "repository", "Broken parser", "Details", ["pytest"], Mock(), max_attempts=0
            )

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_records_diagnosis_and_avoid_list_on_attempt(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        propose.side_effect = [self._fix_result(1), self._fix_result(2)]
        apply_and_test.side_effect = [
            self._test_outcome(False, 1),
            self._test_outcome(True, 2),
        ]
        diagnose.return_value = Diagnosis(
            reason="wrong_file", explanation="The bug is not in module_1.py."
        )

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock()
        )

        first_attempt = result.attempts[0]
        self.assertEqual(first_attempt.diagnosis.reason, "wrong_file")
        self.assertEqual(
            first_attempt.avoid_file_paths_after, ["module_1.py"]
        )
        self.assertIsNone(result.attempts[1].diagnosis)
        self.assertEqual(result.attempts[1].avoid_file_paths_after, ["module_1.py"])

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_records_exploration_steps_on_attempt(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        fix_result = self._fix_result(1)

        def propose_with_steps(
            repo_path: str,
            issue_title: str,
            issue_body: str,
            client: object,
            *,
            test_command: list[str] | None = None,
            protected_paths: list[str] | None = None,
            exploration_steps: list[ExplorationStep],
        ) -> FixResult:
            exploration_steps.append(
                ExplorationStep(
                    tool="read_file",
                    arguments={"path": "module_1.py"},
                    ok=True,
                    result_size=9,
                    result_unit="characters",
                )
            )
            return fix_result

        propose.side_effect = propose_with_steps
        apply_and_test.return_value = self._test_outcome(True, 1)

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock()
        )

        self.assertEqual(len(result.attempts[0].exploration_steps), 1)
        self.assertEqual(
            result.attempts[0].exploration_steps[0].tool, "read_file"
        )
        self.assertEqual(
            result.attempts[0].exploration_steps[0].arguments,
            {"path": "module_1.py"},
        )

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_rejected_test_file_does_not_consume_attempt(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        fix_result = self._fix_result(1)
        propose.side_effect = [
            RejectedProposalError(
                "tests/test_parser.py",
                "test_file",
                "tests/test_parser.py is a test file.",
            ),
            fix_result,
        ]
        apply_and_test.return_value = self._test_outcome(True, 1)

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock(),
            max_attempts=1,
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(len(result.attempts), 1)
        self.assertEqual(len(result.guard_events), 1)
        event = result.guard_events[0]
        self.assertEqual(event.attempt, 1)
        self.assertEqual(event.file_path, "tests/test_parser.py")
        self.assertEqual(event.kind, "test_file")
        self.assertIn("is a test file", event.reason)
        self.assertEqual(apply_and_test.call_count, 1)
        retry_body = propose.call_args_list[1].args[2]
        self.assertIn("rejected", retry_body)
        self.assertIn("tests/test_parser.py", retry_body)

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_rejected_nonexistent_path_is_retried(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        fix_result = self._fix_result(1)
        propose.side_effect = [
            RejectedProposalError(
                "missing.py", "nonexistent_path", "File does not exist."
            ),
            fix_result,
        ]
        apply_and_test.return_value = self._test_outcome(True, 1)

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock()
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(result.guard_events[0].kind, "nonexistent_path")
        self.assertEqual(result.guard_events[0].file_path, "missing.py")
        retry_body = propose.call_args_list[1].args[2]
        self.assertIn("does not exist", retry_body)

    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_guard_rejection_cap_ends_run_failed(
        self, propose: Mock, apply_and_test: Mock
    ) -> None:
        propose.side_effect = [
            RejectedProposalError(
                f"tests/test_{number}.py", "test_file", "Test file."
            )
            for number in range(3)
        ]

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock()
        )

        self.assertFalse(result.succeeded)
        self.assertEqual(result.attempts, [])
        self.assertEqual(len(result.guard_events), 3)
        self.assertEqual(propose.call_count, 3)
        apply_and_test.assert_not_called()

    @patch("swe_agent.agent.loop.diagnose_failure")
    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_forwards_protected_paths_to_proposal_and_application(
        self, propose: Mock, apply_and_test: Mock, diagnose: Mock
    ) -> None:
        fix_result = self._fix_result(1)
        propose.return_value = fix_result
        apply_and_test.return_value = self._test_outcome(True, 1)

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock(),
            protected_paths=["fixtures/helper.py"],
        )

        self.assertTrue(result.succeeded)
        self.assertEqual(
            propose.call_args.kwargs["protected_paths"],
            ["fixtures/helper.py"],
        )
        self.assertEqual(
            apply_and_test.call_args.kwargs["protected_paths"],
            ["fixtures/helper.py"],
        )

    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_forwards_environment_test_runner_and_timeout(
        self, propose: Mock, apply_and_test: Mock
    ) -> None:
        environment_runner = Mock()

        propose.return_value = self._fix_result(1)
        apply_and_test.return_value = self._test_outcome(True, 1)

        resolve_issue(
            "repository",
            "Broken parser",
            "Details",
            ["pytest"],
            Mock(),
            test_runner=environment_runner,
            test_timeout_seconds=77.0,
        )

        self.assertIs(
            apply_and_test.call_args.kwargs["test_runner"],
            environment_runner,
        )
        self.assertEqual(
            apply_and_test.call_args.kwargs["timeout_seconds"],
            77.0,
        )

    @patch("swe_agent.agent.loop.apply_and_test")
    @patch("swe_agent.agent.loop.propose_fix")
    def test_records_test_patch_guard_event(
        self, propose: Mock, apply_and_test: Mock
    ) -> None:
        propose.side_effect = RejectedProposalError(
            "fixtures/helper.py",
            "test_patch_file",
            "fixtures/helper.py is part of the benchmark test patch.",
        )

        result = resolve_issue(
            "repository", "Broken parser", "Details", ["pytest"], Mock(),
            protected_paths=["fixtures/helper.py"],
        )

        self.assertFalse(result.succeeded)
        self.assertEqual(result.guard_events[0].kind, "test_patch_file")
        self.assertEqual(result.guard_events[0].file_path, "fixtures/helper.py")
        apply_and_test.assert_not_called()


if __name__ == "__main__":
    unittest.main()
