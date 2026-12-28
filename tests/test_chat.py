"""Unit tests for the UI-independent chat service."""

from __future__ import annotations

import unittest

from jarvis.core.chat import ChatService


class FakeProvider:
    """In-memory provider; no network or credentials are used."""

    def __init__(self, response: str = "fake response") -> None:
        self.response = response
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.response


class ChatServiceTests(unittest.TestCase):
    def test_chat_uses_provider_contract(self) -> None:
        provider = FakeProvider("fake response")
        service = ChatService(provider)

        result = service.chat("Hello, J.A.R.V.I.S.")

        self.assertEqual(result, "fake response")
        self.assertEqual(
            provider.calls,
            [[{"role": "user", "content": "Hello, J.A.R.V.I.S."}]],
        )

    def test_provider_implementation_can_be_swapped(self) -> None:
        first = FakeProvider("first response")
        second = FakeProvider("second response")

        self.assertEqual(ChatService(first).chat("Hello"), "first response")
        self.assertEqual(ChatService(second).chat("Hello"), "second response")
        self.assertEqual(len(first.calls), 1)
        self.assertEqual(len(second.calls), 1)

    def test_blank_message_does_not_call_provider(self) -> None:
        provider = FakeProvider()

        with self.assertRaisesRegex(ValueError, "non-empty"):
            ChatService(provider).chat("  \t  ")

        self.assertEqual(provider.calls, [])

    def test_blank_provider_response_is_rejected(self) -> None:
        provider = FakeProvider("  ")

        with self.assertRaisesRegex(ValueError, "empty response"):
            ChatService(provider).chat("Hello")


if __name__ == "__main__":
    unittest.main()
