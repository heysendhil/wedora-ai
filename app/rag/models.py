"""Shared data structures passed between the RAG pipeline modules."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A single loaded knowledge-base document, before chunking."""

    content: str
    source_path: str
    category: str
    title: str


@dataclass(frozen=True)
class Chunk:
    """A chunk of a document, ready to be embedded and stored."""

    id: str
    content: str
    source_path: str
    category: str
    title: str
    chunk_index: int


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by the vector store for a query, with its distance score."""

    content: str
    source_path: str
    category: str
    title: str
    chunk_index: int
    distance: float


@dataclass(frozen=True)
class SourceMetadata:
    """De-duplicated source attribution shown alongside a generated answer."""

    source_path: str
    category: str
    title: str


@dataclass(frozen=True)
class RAGAnswer:
    """The result of a RAG query: a grounded answer plus the sources used."""

    answer: str
    sources: list[SourceMetadata] = field(default_factory=list)
