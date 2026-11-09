"""In-memory conversation history for a single chat session."""

from __future__ import annotations


class ConversationMemory:
    """Holds the message history for one conversation session."""

    def __init__(self) -> None:
        self._messages: list[dict[str, str]] = []

    def add_message(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})

    def get_history(self) -> list[dict[str, str]]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()
