"""Runs the RAG retrieval test dataset against a Retriever.

This checks retrieval quality only — whether the vector store surfaces chunks
from a question's expected source document(s). It does not call the LLM or
score generated answers; that's future evaluation work, deliberately left out
for now.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.evaluation.dataset import RetrievalTestCase
from app.rag.models import RetrievedChunk
from app.rag.retriever import DEFAULT_TOP_K, Retriever


@dataclass(frozen=True)
class RetrievalTestResult:
    test_case: RetrievalTestCase
    retrieved_chunks: list[RetrievedChunk]

    @property
    def retrieved_source_documents(self) -> set[str]:
        return {chunk.source_path for chunk in self.retrieved_chunks}

    @property
    def expected_sources_found(self) -> set[str]:
        return set(self.test_case.relevant_source_documents) & self.retrieved_source_documents

    @property
    def hit(self) -> bool:
        """True if at least one expected source document was retrieved."""
        return bool(self.expected_sources_found)


def run_retrieval_tests(
    retriever: Retriever,
    test_cases: list[RetrievalTestCase],
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievalTestResult]:
    """Run every test case's question through the retriever and collect results."""
    return [
        RetrievalTestResult(test_case=test_case, retrieved_chunks=retriever.retrieve(test_case.question, top_k=top_k))
        for test_case in test_cases
    ]
