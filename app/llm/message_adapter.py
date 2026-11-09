"""Converts OpenAI-style chat message dicts into Gemini's Content format.

The rest of the app builds conversation history as plain
{"role": "system"|"user"|"assistant", "content": str} dicts (used throughout,
e.g. app/rag/rag_service.py) — this keeps that one shared shape and adapts it
to the Gemini SDK only at this boundary, so callers don't need to know which
provider is underneath.
"""

from __future__ import annotations

from google.genai import types

_ROLE_MAP = {"user": "user", "assistant": "model"}


def to_gemini_contents(messages: list[dict[str, str]]) -> tuple[str | None, list[types.Content]]:
    """Split OpenAI-style messages into (system_instruction, contents).

    Gemini takes the system prompt as separate generation config, not as a
    message inside the conversation itself.
    """
    system_instruction: str | None = None
    contents: list[types.Content] = []

    for message in messages:
        role = message["role"]
        if role == "system":
            system_instruction = (
                f"{system_instruction}\n\n{message['content']}" if system_instruction else message["content"]
            )
            continue
        contents.append(types.Content(role=_ROLE_MAP.get(role, role), parts=[types.Part(text=message["content"])]))

    return system_instruction, contents
