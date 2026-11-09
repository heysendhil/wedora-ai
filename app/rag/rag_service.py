"""Generates answers grounded in retrieved knowledge-base context (RAG)."""

from __future__ import annotations

import logging

from app.llm.service import LLMService
from app.rag.models import RAGAnswer, RetrievedChunk, SourceMetadata
from app.rag.retriever import DEFAULT_TOP_K, Retriever

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are Wedora, an intelligent wedding planning assistant. Answer the "
    "user's question using ONLY the information in the provided context from "
    "Wedora's knowledge base. If the context does not contain enough "
    "information to answer confidently, say so explicitly rather than "
    "guessing or using outside knowledge. Reference which source(s) you used "
    "by number, e.g. [Source 1]."
)

NO_CONTEXT_ANSWER = "I don't have enough information in my knowledge base to answer that yet."


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = [
        f"[Source {index}: {chunk.title} ({chunk.source_path})]\n{chunk.content}"
        for index, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n".join(blocks)


def _deduplicate_sources(chunks: list[RetrievedChunk]) -> list[SourceMetadata]:
    seen: set[str] = set()
    sources: list[SourceMetadata] = []
    for chunk in chunks:
        if chunk.source_path in seen:
            continue
        seen.add(chunk.source_path)
        sources.append(
            SourceMetadata(source_path=chunk.source_path, category=chunk.category, title=chunk.title)
        )
    return sources


class RAGService:
    """Ties retrieval and generation together: retrieve context, then ask the LLM."""

    def __init__(self, retriever: Retriever, llm_service: LLMService, top_k: int = DEFAULT_TOP_K) -> None:
        self._retriever = retriever
        self._llm_service = llm_service
        self._top_k = top_k

    def answer(self, question: str) -> RAGAnswer:
        chunks = self._retriever.retrieve(question, top_k=self._top_k)

        if not chunks:
            logger.warning("No chunks retrieved for question: %r", question)
            return RAGAnswer(answer=NO_CONTEXT_ANSWER, sources=[])

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{_format_context(chunks)}\n\nQuestion: {question}",
            },
        ]

        answer_text = self._llm_service.get_response(messages)

        return RAGAnswer(answer=answer_text, sources=_deduplicate_sources(chunks))
