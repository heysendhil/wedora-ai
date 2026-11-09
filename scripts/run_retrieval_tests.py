"""Runs the RAG retrieval test dataset and displays retrieved chunks per question.

This exercises retrieval quality only: for each test question in
data/evaluation/rag_test_questions.json, it shows the top-k chunks the
retriever returns and flags whether any came from the question's expected
source document(s). It does not call the LLM or evaluate generated answers —
that's future evaluation work.

Usage:
    python scripts/run_retrieval_tests.py

Run scripts/build_knowledge_base.py first so the vector store has something to
retrieve from.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import load_settings
from app.evaluation.dataset import load_test_cases
from app.evaluation.retrieval_test import run_retrieval_tests
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOP_K = 4


def _preview(text: str, length: int = 160) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= length else collapsed[:length].rstrip() + "…"


def main() -> None:
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    persist_dir = PROJECT_ROOT / settings.chroma_persist_dir
    vector_store = VectorStore(persist_dir=persist_dir, collection_name=settings.chroma_collection_name)

    if vector_store.count() == 0:
        print("Vector store is empty. Run `python scripts/build_knowledge_base.py` first.")
        sys.exit(1)

    embedding_service = EmbeddingService(settings)
    retriever = Retriever(embedding_service, vector_store)

    test_cases = load_test_cases()
    results = run_retrieval_tests(retriever, test_cases, top_k=TOP_K)

    hits = 0
    for index, result in enumerate(results, start=1):
        case = result.test_case
        print("=" * 88)
        print(f"[{index}/{len(results)}] Q: {case.question}")
        print(f"Expected category: {case.expected_category}")
        print(f"Expected information: {case.expected_information}")
        print(f"Expected source(s): {', '.join(case.relevant_source_documents)}")
        print("-" * 88)

        if not result.retrieved_chunks:
            print("  (no chunks retrieved)")

        for rank, chunk in enumerate(result.retrieved_chunks, start=1):
            marker = "✓" if chunk.source_path in case.relevant_source_documents else " "
            print(
                f"  {marker} #{rank} [{chunk.category}] {chunk.title} "
                f"({chunk.source_path}) — distance={chunk.distance:.4f}"
            )
            print(f"      {_preview(chunk.content)}")

        if result.hit:
            hits += 1
        status = "HIT" if result.hit else "MISS"
        found = ", ".join(result.expected_sources_found) or "none"
        print(f"Result: {status} (expected source(s) found: {found})")
        print()

    print("=" * 88)
    print(f"Summary: {hits}/{len(results)} questions retrieved at least one expected source (top_k={TOP_K}).")


if __name__ == "__main__":
    main()
