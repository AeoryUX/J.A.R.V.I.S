"""UI-independent chat orchestration with a replaceable LLM provider.

The service accepts one user message and returns one provider response. It
contains no UI or networking code; backends implement ``ChatProvider``.
"""

from __future__ import annotations

from typing import Protocol


class ChatProvider(Protocol):
    """Contract for an LLM backend used by :class:`ChatService`."""

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Return assistant text for a list of role/content messages."""
        ...


class ChatService:
    """Send user messages through any ``ChatProvider`` implementation."""

    def __init__(self, provider: ChatProvider) -> None:
        self._provider = provider

    def chat(self, message: str) -> str:
        """Return the provider response for one non-blank user message.

        The provider receives a single user message. Backend errors are allowed
        to propagate so callers can handle them appropriately.
        """
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message must be a non-empty string.")

        response = self._provider.chat(
            [{"role": "user", "content": message}]
        )
        if not isinstance(response, str) or not response.strip():
            raise ValueError("Provider returned an empty response.")
        return response
