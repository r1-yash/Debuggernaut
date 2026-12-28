import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from google.genai import types

from swe_agent.agent.fixer import (
    DEFAULT_PROPOSAL_VALIDATION_RETRIES,
    DEFAULT_TOOL_RESULT_MAX_CHARS,
    ExplorationStep,
    ProposalValidationError,
    _tool_result_char_limit,
    list_directory,
    propose_fix,
    read_file,
    search_code,
)
from swe_agent.agent.guardrails import RejectedProposalError
from swe_agent.llm import ProviderUnavailable


class FixerTests(unittest.TestCase):
    def test_proposes_fix_from_mocked_genai_client(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            chat = client.chats.create.return_value
            chat.get_history.return_value = []
            client.models.generate_content.return_value.parsed = {
                "file_path": "parser.py",
                "edits": [
                    {"old_text": "return None", "new_text": "return {}"}
                ],
                "reasoning": "Return an empty mapping instead of None.",
            }

            result = propose_fix(
                str(repository),
                "Parser returns None",
                "Empty inputs should return an empty mapping.",
                client,
            )

            self.assertEqual(result.file_path, "parser.py")
            self.assertEqual(result.original_content, "def parse():\n    return None\n")
            self.assertEqual(result.new_content, "def parse():\n    return {}\n")
            self.assertEqual(
                result.reasoning, "Return an empty mapping instead of None."
            )
            config = client.models.generate_content.call_args.kwargs["config"]
            self.assertIsNone(config.tools)
            self.assertEqual(config.response_mime_type, "application/json")
            chat_config = client.chats.create.call_args.kwargs["config"]
            self.assertEqual(len(chat_config.tools), 3)
            chat.send_message.assert_called_once_with(
                "Issue title: Parser returns None\n\n"
                "Issue body:\nEmpty inputs should return an empty mapping."
            )

    def test_raises_when_tool_call_cap_has_no_final_answer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            client = Mock()
            chat = client.chats.create.return_value
            chat.get_history.return_value = []
            client.models.generate_content.return_value.parsed = None
            client.models.generate_content.return_value.text = None

            with self.assertRaisesRegex(ValueError, "parseable structured response"):
                propose_fix(str(repository), "Needs a fix", "Details", client)

    def test_records_exploration_steps_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            chat = client.chats.create.return_value
            chat.get_history.return_value = []
            client.models.generate_content.return_value.parsed = {
                "file_path": "parser.py",
                "edits": [
                    {"old_text": "return None", "new_text": "return {}"}
                ],
                "reasoning": "Return an empty mapping instead of None.",
            }
            steps: list[ExplorationStep] = []

            def send_message(prompt: str) -> Mock:
                tools = client.chats.create.call_args.kwargs["config"].tools
                tools[0]("parser.py")
                tools[1](".")
                tools[2]("def parse")
                return Mock()

            chat.send_message.side_effect = send_message

            result = propose_fix(
                str(repository), "Parser returns None", "Details", client,
                exploration_steps=steps,
            )

            self.assertEqual(
                [step.tool for step in steps],
                ["read_file", "list_directory", "search_code"],
            )
            self.assertEqual(result.exploration_steps, steps)
            self.assertTrue(all(step.ok for step in steps))
            self.assertGreater(steps[0].result_size, 0)
            self.assertEqual(steps[0].result_unit, "characters")
            self.assertEqual(steps[1].result_unit, "entries")
            self.assertEqual(steps[2].result_unit, "lines")
            self.assertEqual(steps[0].arguments, {"path": "parser.py"})
            self.assertEqual(steps[2].arguments, {"query": "def parse"})

    def test_records_failed_exploration_step(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            chat = client.chats.create.return_value
            chat.get_history.return_value = []
            client.models.generate_content.return_value.parsed = {
                "file_path": "parser.py",
                "edits": [{"old_text": "return None", "new_text": "return {}"}],
                "reasoning": "Return a mapping.",
            }
            steps: list[ExplorationStep] = []

            def send_message(prompt: str) -> Mock:
                tools = client.chats.create.call_args.kwargs["config"].tools
                with self.assertRaisesRegex(ValueError, "does not exist"):
                    tools[0]("missing.py")
                return Mock()

            chat.send_message.side_effect = send_message

            propose_fix(
                str(repository), "Parser returns None", "Details", client,
                exploration_steps=steps,
            )

            self.assertEqual(len(steps), 1)
            self.assertFalse(steps[0].ok)
            self.assertEqual(steps[0].result_size, 0)
            self.assertIn("missing.py", steps[0].error)

    def test_rejects_test_file_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "tests").mkdir()
            (repository / "tests" / "test_parser.py").write_text("def test_x():\n")
            client = Mock()
            client.chats.create.return_value.get_history.return_value = []
            client.models.generate_content.return_value.parsed = {
                "file_path": "tests/test_parser.py",
                "edits": [
                    {
                        "old_text": "def test_x():\n",
                        "new_text": "def test_x():\n    assert False\n",
                    }
                ],
                "reasoning": "Change the test.",
            }

            with self.assertRaises(RejectedProposalError) as context:
                propose_fix(
                    str(repository), "Parser returns None", "Details", client,
                    test_command=["pytest"],
                )

            self.assertEqual(context.exception.kind, "test_file")
            self.assertEqual(
                context.exception.file_path, "tests/test_parser.py"
            )
            self.assertEqual(
                (repository / "tests" / "test_parser.py").read_text(),
                "def test_x():\n",
            )

    def test_rejects_test_patch_file_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            fixtures = repository / "fixtures"
            fixtures.mkdir()
            (fixtures / "helper.py").write_text("VALUE = 1\n")
            client = Mock()
            client.chats.create.return_value.get_history.return_value = []
            client.models.generate_content.return_value.parsed = {
                "file_path": "fixtures/helper.py",
                "edits": [{"old_text": "VALUE = 1", "new_text": "VALUE = 2"}],
                "reasoning": "Change the fixture.",
            }

            with self.assertRaises(RejectedProposalError) as context:
                propose_fix(
                    str(repository), "Parser returns None", "Details", client,
                    protected_paths=["fixtures/helper.py"],
                )

            self.assertEqual(context.exception.kind, "test_patch_file")
            self.assertIn("benchmark test patch", context.exception.reason)
            self.assertEqual(
                (fixtures / "helper.py").read_text(), "VALUE = 1\n"
            )

    def test_rejects_nonexistent_path_as_retryable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            client = Mock()
            client.chats.create.return_value.get_history.return_value = []
            client.models.generate_content.return_value.parsed = {
                "file_path": "missing.py",
                "edits": [{"old_text": "a", "new_text": "b"}],
                "reasoning": "Guess.",
            }

            with self.assertRaises(RejectedProposalError) as context:
                propose_fix(
                    str(repository), "Parser returns None", "Details", client
                )

            self.assertEqual(context.exception.kind, "nonexistent_path")
            self.assertEqual(context.exception.file_path, "missing.py")
            self.assertIn("does not exist", context.exception.reason)

    def test_reading_test_files_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "tests").mkdir()
            test_file = repository / "tests" / "test_parser.py"
            test_file.write_text("def test_parse():\n    assert True\n")

            content = read_file(str(repository), "tests/test_parser.py")

            self.assertIn("test_parse", content)

    def test_read_file_truncates_to_char_budget_with_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "big.py").write_text("x" * 100)

            content = read_file(str(repository), "big.py", _max_chars=10)

            self.assertEqual(
                content, "x" * 10 + "\n[truncated: 90 more chars]"
            )
            self.assertEqual(
                read_file(str(repository), "big.py"), "x" * 100
            )

    def test_search_code_caps_a_single_huge_match_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "bundle.js").write_text(
                "needle " + "y" * 5_000 + "\n"
            )

            matches = search_code(
                str(repository), "needle", _max_chars=200
            )

            self.assertEqual(len(matches), 2)
            self.assertEqual(len(matches[0]), 200)
            self.assertIn("bundle.js", matches[0])
            marker = re.fullmatch(
                r"\[truncated: (\d+) more chars\]", matches[1]
            )
            self.assertIsNotNone(marker)
            self.assertGreater(int(marker.group(1)), 4_000)

    def test_search_code_marks_the_silent_line_cap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "many.py").write_text(
                "\n".join("needle" for _ in range(60)) + "\n"
            )

            matches = search_code(str(repository), "needle")

            self.assertEqual(len(matches), 51)
            self.assertRegex(
                matches[-1], r"^\[truncated: (\d+) more chars\]$"
            )

    def test_list_directory_truncates_to_char_budget_with_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            for number in range(30):
                (repository / f"file_{number:02d}.py").touch()

            entries = list_directory(str(repository), _max_chars=25)

            self.assertEqual(entries[:2], ["file_00.py", "file_01.py"])
            self.assertEqual(len(entries), 3)
            self.assertRegex(
                entries[-1], r"^\[truncated: (\d+) more chars\]$"
            )

    def test_drops_unanswered_gemini_function_call_from_fix_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text(
                "def parse():\n    return None\n"
            )
            client = Mock()
            chat = client.chats.create.return_value
            chat.get_history.return_value = [
                types.Content(
                    role="user", parts=[types.Part.from_text(text="Issue")]
                ),
                types.Content(
                    role="model",
                    parts=[
                        types.Part.from_function_call(
                            name="read_file", args={}
                        )
                    ],
                ),
            ]
            client.models.generate_content.return_value.parsed = {
                "file_path": "parser.py",
                "edits": [
                    {"old_text": "return None", "new_text": "return {}"}
                ],
                "reasoning": "Return an empty mapping instead of None.",
            }

            propose_fix(
                str(repository), "Parser returns None", "Details", client
            )

            contents = (
                client.models.generate_content.call_args.kwargs["contents"]
            )
            self.assertEqual(
                [content.role for content in contents], ["user", "user"]
            )
            self.assertFalse(
                any(
                    part.function_call
                    for content in contents
                    for part in (content.parts or [])
                )
            )

    def test_retries_invalid_proposal_and_records_each_response(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            chat = client.chats.create.return_value
            chat.get_history.return_value = []
            steps: list[ExplorationStep] = []

            def send_message(prompt: str) -> Mock:
                tools = client.chats.create.call_args.kwargs["config"].tools
                tools[0]("parser.py")
                return Mock()

            chat.send_message.side_effect = send_message
            invalid = SimpleNamespace(
                parsed={
                    "file_path": "parser.py",
                    "edits": None,
                    "reasoning": "Forgot the content.",
                },
                text=(
                    '{"file_path": "parser.py", "edits": null, '
                    '"reasoning": "Forgot the content."}'
                ),
            )
            valid = SimpleNamespace(
                parsed={
                    "file_path": "parser.py",
                    "edits": [
                        {"old_text": "return None", "new_text": "return {}"}
                    ],
                    "reasoning": "Return a mapping.",
                },
                text=(
                    '{"file_path": "parser.py", "edits": '
                    '[{"old_text": "return None", "new_text": "return {}"}], '
                    '"reasoning": "Return a mapping."}'
                ),
            )
            client.models.generate_content.side_effect = [invalid, valid]

            result = propose_fix(
                str(repository), "Parser returns None", "Details", client,
                exploration_steps=steps,
            )

            self.assertEqual(client.models.generate_content.call_count, 2)
            self.assertEqual([step.tool for step in steps], ["read_file"])
            self.assertEqual(result.exploration_steps, steps)
            self.assertEqual(len(result.proposal_attempts), 2)
            first, second = result.proposal_attempts
            self.assertFalse(first.valid)
            self.assertIn("edits", first.validation_error)
            self.assertNotIn("input_value", first.validation_error)
            self.assertEqual(first.raw_response, invalid.text)
            self.assertEqual(first.parsed_proposal["edits"], None)
            self.assertTrue(second.valid)
            self.assertIsNone(second.validation_error)
            self.assertEqual(result.new_content, "def parse():\n    return {}\n")

            repair_contents = (
                client.models.generate_content.call_args_list[1].kwargs["contents"]
            )
            repair_prompt = repair_contents[-1].parts[0].text
            self.assertIn("could not be validated", repair_prompt)
            self.assertIn("edits", repair_prompt)
            self.assertIn("must not be null", repair_prompt)

    def test_exhausts_bounded_retries_for_invalid_proposals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            client.chats.create.return_value.get_history.return_value = []
            client.models.generate_content.return_value = SimpleNamespace(
                parsed={
                    "file_path": "parser.py",
                    "edits": None,
                    "reasoning": "Still invalid.",
                },
                text='{"file_path": "parser.py", "edits": null}',
            )

            with self.assertRaises(ProposalValidationError) as raised:
                propose_fix(
                    str(repository), "Parser returns None", "Details", client
                )

            self.assertEqual(
                client.models.generate_content.call_count,
                DEFAULT_PROPOSAL_VALIDATION_RETRIES + 1,
            )
            attempts = raised.exception.proposal_attempts
            self.assertEqual(len(attempts), DEFAULT_PROPOSAL_VALIDATION_RETRIES + 1)
            self.assertTrue(all(not attempt.valid for attempt in attempts))
            self.assertTrue(all(attempt.raw_response for attempt in attempts))
            self.assertIn("schema validation", str(raised.exception))
            self.assertIn("3 attempt", str(raised.exception))

    def test_exhausted_invalid_proposals_keep_exploration_steps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            chat = client.chats.create.return_value
            chat.get_history.return_value = []
            client.models.generate_content.return_value = SimpleNamespace(
                parsed={
                    "file_path": "parser.py",
                    "edits": None,
                    "reasoning": "Still invalid.",
                },
                text='{"file_path": "parser.py", "edits": null}',
            )
            steps: list[ExplorationStep] = []

            def send_message(prompt: str) -> Mock:
                tools = client.chats.create.call_args.kwargs["config"].tools
                tools[0]("parser.py")
                return Mock()

            chat.send_message.side_effect = send_message

            with self.assertRaises(ProposalValidationError) as raised:
                propose_fix(
                    str(repository), "Parser returns None", "Details", client,
                    exploration_steps=steps,
                )

            self.assertEqual([step.tool for step in steps], ["read_file"])
            self.assertEqual(raised.exception.exploration_steps, steps)
            self.assertEqual(
                raised.exception.exploration_steps[0].arguments,
                {"path": "parser.py"},
            )

    def test_does_not_retry_provider_rejections_as_invalid_proposals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            client.chats.create.return_value.get_history.return_value = []
            client.models.generate_content.side_effect = ProviderUnavailable(
                "Provider rejected the request as invalid (HTTP 400)."
            )

            with self.assertRaises(ProviderUnavailable):
                propose_fix(
                    str(repository), "Parser returns None", "Details", client
                )

            self.assertEqual(client.models.generate_content.call_count, 1)

    def test_preserves_invalid_response_before_a_later_provider_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            client.chats.create.return_value.get_history.return_value = []
            client.models.generate_content.side_effect = [
                SimpleNamespace(
                    parsed={
                        "file_path": "parser.py",
                        "edits": None,
                        "reasoning": "Invalid.",
                    },
                    text='{"file_path": "parser.py", "edits": null}',
                ),
                ProviderUnavailable("HTTP 400"),
            ]

            with self.assertRaises(ProviderUnavailable) as raised:
                propose_fix(
                    str(repository), "Parser returns None", "Details", client
                )

            self.assertEqual(client.models.generate_content.call_count, 2)
            self.assertEqual(len(raised.exception.proposal_attempts), 1)
            self.assertFalse(raised.exception.proposal_attempts[0].valid)

    def test_unparseable_proposals_are_retried_and_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            repository = Path(temporary_dir)
            (repository / "parser.py").write_text("def parse():\n    return None\n")
            client = Mock()
            client.chats.create.return_value.get_history.return_value = []
            client.models.generate_content.return_value = SimpleNamespace(
                parsed=None, text=None
            )

            with self.assertRaises(ProposalValidationError) as raised:
                propose_fix(
                    str(repository), "Parser returns None", "Details", client
                )

            self.assertEqual(
                client.models.generate_content.call_count,
                DEFAULT_PROPOSAL_VALIDATION_RETRIES + 1,
            )
            self.assertEqual(
                len(raised.exception.proposal_attempts),
                DEFAULT_PROPOSAL_VALIDATION_RETRIES + 1,
            )
            self.assertTrue(
                all(
                    attempt.raw_response is None
                    and attempt.parsed_proposal is None
                    for attempt in raised.exception.proposal_attempts
                )
            )
            self.assertIn(
                "parseable structured response",
                raised.exception.proposal_attempts[0].validation_error,
            )

    def test_tool_result_budget_is_ten_percent_of_input_limit(self) -> None:
        self.assertEqual(
            _tool_result_char_limit(
                SimpleNamespace(max_input_tokens=1_000_000)
            ),
            200_000,
        )
        self.assertEqual(
            _tool_result_char_limit(SimpleNamespace(max_input_tokens=None)),
            DEFAULT_TOOL_RESULT_MAX_CHARS,
        )


if __name__ == "__main__":
    unittest.main()
