"""Request/response models for the Wedora HTTP API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class ChatRequest(BaseModel):
    message: str


class MessageOut(BaseModel):
    role: str
    content: str
    created_at: datetime


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationSummary):
    messages: list[MessageOut]
    plan_state: dict
    budget_status: str
    retrieved_knowledge: list[str]


class HealthResponse(BaseModel):
    status: str
    google_connected: bool
