"""Thin terminal presentation for the J.A.R.V.I.S. chat service."""

from __future__ import annotations

import sys
from typing import TextIO

from jarvis.core.chat import ChatService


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

    output_stream.write(
        "J.A.R.V.I.S. offline chat. Type 'exit' or 'quit' to stop.\n"
    )
    while True:
        output_stream.write("> ")
        output_stream.flush()
        line = input_stream.readline()
        if line == "":
            output_stream.write("\n")
            return

        message = line.strip()
        if message.lower() in {"exit", "quit"}:
            return
        if not message:
            output_stream.write("Please enter a non-blank message.\n")
            continue

        response = service.chat(message)
        output_stream.write(f"{response}\n")
        output_stream.flush()


def main() -> None:
    """Run the offline CLI without credentials or network access."""
    run_cli(ChatService(EchoProvider()))


if __name__ == "__main__":
    main()
