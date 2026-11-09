"""In-memory conversation storage for the Wedora HTTP API.

Deliberately not backed by a database or disk file: WeddingRequirementsMemory
(app/memory/requirements.py) is explicitly session-scoped/in-process-only by
design ("no personal information outlives the session/process"), and this
store extends the same guarantee to conversation history — everything here
is lost on process restart.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.memory.requirements import WeddingRequirementsMemory

DEFAULT_TITLE = "New conversation"
_TITLE_MAX_LENGTH = 60


@dataclass
class Message:
    role: str
    content: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class Conversation:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    title: str = DEFAULT_TITLE
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    messages: list[Message] = field(default_factory=list)
    memory: WeddingRequirementsMemory = field(default_factory=WeddingRequirementsMemory)
    plan_state: dict = field(default_factory=dict)
    budget_status: str = "not_applicable"
    retrieved_knowledge: list[str] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)

    def maybe_set_title(self, first_user_message: str) -> None:
        if self.title != DEFAULT_TITLE:
            return
        title = first_user_message.strip().splitlines()[0] if first_user_message.strip() else DEFAULT_TITLE
        if len(title) > _TITLE_MAX_LENGTH:
            title = title[: _TITLE_MAX_LENGTH - 1].rstrip() + "…"
        self.title = title or DEFAULT_TITLE


class ConversationStore:
    """Simple process-wide registry of conversations, keyed by id."""

    def __init__(self) -> None:
        self._conversations: dict[str, Conversation] = {}

    def create(self) -> Conversation:
        conversation = Conversation()
        self._conversations[conversation.id] = conversation
        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        return self._conversations.get(conversation_id)

    def list(self) -> list[Conversation]:
        return sorted(self._conversations.values(), key=lambda c: c.updated_at, reverse=True)

    def delete(self, conversation_id: str) -> bool:
        return self._conversations.pop(conversation_id, None) is not None
