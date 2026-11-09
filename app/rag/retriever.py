"""Retrieves knowledge-base chunks relevant to a user's question."""

from __future__ import annotations

import logging

from app.rag.embeddings import EmbeddingService
from app.rag.models import RetrievedChunk
from app.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 4


class Retriever:
    """Combines the embedding service and vector store into a single retrieve() call."""

    def __init__(self, embedding_service: EmbeddingService, vector_store: VectorStore) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """Embed the question and return the top_k most relevant chunks."""
        query_embedding = self._embedding_service.embed_query(question)
        chunks = self._vector_store.query(query_embedding, top_k=top_k)
        logger.info("Retrieved %d chunk(s) for question: %r", len(chunks), question)
        return chunks
