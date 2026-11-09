"""Reusable LLM service: wraps the Google Gemini chat API.

Keeps LLM configuration (API key, model) and error handling in one place, separate
from any business logic (CLI, Streamlit UI, future agents) that consumes it.
"""

from __future__ import annotations

import logging

from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.config.settings import Settings
from app.llm.message_adapter import to_gemini_contents

logger = logging.getLogger(__name__)


class LLMServiceError(Exception):
    """Raised when the LLM service fails to produce a response."""


class LLMService:
    """Reusable wrapper around the Gemini chat API."""

    def __init__(self, settings: Settings) -> None:
        self._model = settings.google_model
        self._client = genai.Client(api_key=settings.google_api_key)

    def get_response(self, messages: list[dict[str, str]]) -> str:
        """Send chat messages to the LLM and return the assistant's reply text."""
        logger.info("Sending %d message(s) to model '%s'", len(messages), self._model)

        system_instruction, contents = to_gemini_contents(messages)

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=system_instruction),
            )
        except APIError as exc:
            logger.error("Gemini API call failed: %s", exc)
            raise LLMServiceError(f"Failed to get a response from the LLM: {exc}") from exc

        content = response.text or ""
        logger.info("Received response (%d characters)", len(content))
        return content
