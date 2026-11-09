"""Reusable embedding service wrapping the Google Gemini embeddings API."""

from __future__ import annotations

import logging

from google.genai.errors import APIError
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config.settings import Settings

logger = logging.getLogger(__name__)


class EmbeddingServiceError(Exception):
    """Raised when the embedding service fails to produce embeddings."""


class EmbeddingService:
    """Reusable wrapper around the Gemini embeddings API."""

    def __init__(self, settings: Settings) -> None:
        self._model = settings.google_embedding_model
        self._client = GoogleGenerativeAIEmbeddings(model=self._model, google_api_key=settings.google_api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving input order."""
        if not texts:
            return []

        logger.info("Embedding %d text(s) with model '%s'", len(texts), self._model)

        try:
            return self._client.embed_documents(texts)
        except APIError as exc:
            logger.error("Gemini embeddings call failed: %s", exc)
            raise EmbeddingServiceError(f"Failed to generate embeddings: {exc}") from exc

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([text])[0]
