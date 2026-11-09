"""Chroma-backed vector store for embedded knowledge-base chunks.

This module owns all direct interaction with ChromaDB. Embeddings are always
supplied explicitly by the caller (via the embeddings module) — the store
never generates its own embeddings — so it stays swappable and easy to test
without any network calls.
"""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb

from app.rag.models import Chunk, RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_NAME = "wedora_knowledge"


class VectorStore:
    """Wraps a persistent Chroma collection of knowledge-base chunks."""

    def __init__(self, persist_dir: Path, collection_name: str = DEFAULT_COLLECTION_NAME) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Add (or update, by id) chunks and their pre-computed embeddings."""
        if not chunks:
            return

        self._collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.content for chunk in chunks],
            metadatas=[
                {
                    "source_path": chunk.source_path,
                    "category": chunk.category,
                    "title": chunk.title,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in chunks
            ],
        )
        logger.info("Added/updated %d chunk(s) in the vector store", len(chunks))

    def query(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievedChunk]:
        """Return the top_k chunks closest to query_embedding."""
        if self.count() == 0:
            return []

        results = self._collection.query(query_embeddings=[query_embedding], n_results=top_k)

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]

        return [
            RetrievedChunk(
                content=document,
                source_path=metadata["source_path"],
                category=metadata["category"],
                title=metadata["title"],
                chunk_index=metadata["chunk_index"],
                distance=distance,
            )
            for document, metadata, distance in zip(documents[0], metadatas[0], distances[0])
        ]

    def count(self) -> int:
        """Number of chunks currently stored."""
        return self._collection.count()
