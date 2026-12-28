"""Tests for the thin terminal CLI presentation layer."""

from __future__ import annotations

import io
import unittest

from jarvis.core.chat import ChatService
from jarvis.ui.cli import EchoProvider, run_cli


class FakeProvider:
    """In-memory provider; no network or credentials are used."""

    def __init__(self, response: str = "fake response") -> None:
        self.response = response
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.response


class CliTests(unittest.TestCase):
    def test_message_is_sent_and_quit_exits(self) -> None:
        provider = FakeProvider()
        input_stream = io.StringIO("Hello\nquit\nnot sent\n")
        output_stream = io.StringIO()

        run_cli(
            ChatService(provider),
            input_stream=input_stream,
            output_stream=output_stream,
        )

        self.assertEqual(
            provider.calls,
            [[{"role": "user", "content": "Hello"}]],
        )
        self.assertIn("fake response\n", output_stream.getvalue())
        self.assertEqual(input_stream.read(), "not sent\n")

    def test_blank_input_is_handled_and_exit_stops(self) -> None:
        provider = FakeProvider()
        input_stream = io.StringIO("\n  \t \nexit\n")
        output_stream = io.StringIO()

        run_cli(
            ChatService(provider),
            input_stream=input_stream,
            output_stream=output_stream,
        )

        self.assertEqual(provider.calls, [])
        self.assertEqual(
            output_stream.getvalue().count(
                "Please enter a non-blank message."
            ),
            2,
        )

    def test_help_command_lists_commands_without_calling_provider(self) -> None:
        provider = FakeProvider()
        input_stream = io.StringIO("/help\nquit\n")
        output_stream = io.StringIO()

        run_cli(
            ChatService(provider),
            input_stream=input_stream,
            output_stream=output_stream,
        )

        self.assertEqual(provider.calls, [])
        output = output_stream.getvalue()
        self.assertIn("J.A.R.V.I.S. starter UI", output)
        self.assertIn("Status: offline", output)
        self.assertIn("You > ", output)
        for command in ("/help", "/status", "/clear", "exit", "quit"):
            self.assertIn(command, output)

    def test_status_command_reports_offline_without_calling_provider(self) -> None:
        provider = FakeProvider()
        input_stream = io.StringIO("/status\nquit\n")
        output_stream = io.StringIO()

        run_cli(
            ChatService(provider),
            input_stream=input_stream,
            output_stream=output_stream,
        )

        self.assertEqual(provider.calls, [])
        output = output_stream.getvalue()
        self.assertIn("Status: offline", output)
        self.assertIn("no network or API key required", output)

    def test_offline_echo_provider_handles_message(self) -> None:
        input_stream = io.StringIO("Hello offline\nquit\n")
        output_stream = io.StringIO()

        run_cli(
            ChatService(EchoProvider()),
            input_stream=input_stream,
            output_stream=output_stream,
        )

        self.assertIn("Hello offline\n", output_stream.getvalue())


if __name__ == "__main__":
    unittest.main()
