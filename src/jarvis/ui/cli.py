"""Thin terminal presentation for the J.A.R.V.I.S. chat service."""

from __future__ import annotations

import sys
from typing import TextIO

from jarvis.core.chat import ChatService


STARTUP_BANNER = (
    "J.A.R.V.I.S. starter UI | Status: offline\n"
    "Type /help for commands; exit or quit to stop.\n"
)
HELP_TEXT = (
    "Commands:\n"
    "  /help   Show this help\n"
    "  /status Show offline status\n"
    "  /clear  Clear the terminal\n"
    "  exit    Stop the chat\n"
    "  quit    Stop the chat\n"
)
STATUS_TEXT = "Status: offline; no network or API key required.\n"
# ANSI clear-screen and cursor-home sequences work without a subprocess or
# third-party terminal dependency.
CLEAR_SCREEN = "\033[2J\033[H"


class EchoProvider:
    """Offline demo provider that echoes the latest user message."""

    def chat(self, messages: list[dict[str, str]]) -> str:
        if not messages:
            return ""
        return messages[-1]["content"]


def run_cli(
    service: ChatService,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    """Run the terminal loop with injectable streams for tests."""
    input_stream = sys.stdin if input_stream is None else input_stream
    output_stream = sys.stdout if output_stream is None else output_stream

    output_stream.write(STARTUP_BANNER)
    while True:
        output_stream.write("You > ")
        output_stream.flush()
        line = input_stream.readline()
        if line == "":
            output_stream.write("\n")
            return

        message = line.strip()
        command = message.lower()
        if command in {"exit", "quit"}:
            return
        if not message:
            output_stream.write("Please enter a non-blank message.\n")
            continue
        if command == "/help":
            output_stream.write(HELP_TEXT)
            output_stream.flush()
            continue
        if command == "/status":
            output_stream.write(STATUS_TEXT)
            output_stream.flush()
            continue
        if command == "/clear":
            output_stream.write(CLEAR_SCREEN)
            output_stream.flush()
            continue

        response = service.chat(message)
        output_stream.write(f"J.A.R.V.I.S. > {response}\n")
        output_stream.flush()


def main() -> None:
    """Run the offline CLI without credentials or network access."""
    run_cli(ChatService(EchoProvider()))


if __name__ == "__main__":
    main()
