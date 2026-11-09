"""Splits documents into overlapping, paragraph-aligned chunks for embedding.

Chunking is paragraph-based rather than a fixed character cut: paragraphs are
accumulated into a chunk until adding the next one would exceed chunk_size,
at which point the chunk is closed and the next one starts with the trailing
chunk_overlap characters of the previous chunk, so meaning isn't lost right at
a chunk boundary.
"""

from __future__ import annotations

import logging

from app.rag.models import Chunk, Document

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def _split_into_paragraphs(text: str) -> list[str]:
    return [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Group paragraphs of text into chunks of roughly chunk_size characters."""
    paragraphs = _split_into_paragraphs(text)
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph

        if len(candidate) > chunk_size and current:
            chunks.append(current)
            overlap_text = current[-chunk_overlap:] if chunk_overlap else ""
            current = f"{overlap_text}\n\n{paragraph}".strip()
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk every document, returning Chunk objects that carry source metadata."""
    chunks: list[Chunk] = []

    for document in documents:
        pieces = chunk_text(document.content, chunk_size, chunk_overlap)
        for index, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"{document.source_path}::chunk_{index}",
                    content=piece,
                    source_path=document.source_path,
                    category=document.category,
                    title=document.title,
                    chunk_index=index,
                )
            )

    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))
    return chunks
