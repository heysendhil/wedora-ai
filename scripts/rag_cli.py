"""Simple command-line test harness for the Wedora RAG pipeline.

Usage:
    python scripts/rag_cli.py "What ceremonies are normally included in a traditional Tamil wedding?"
    python scripts/rag_cli.py                     # interactive mode

Run scripts/build_knowledge_base.py first so the vector store has something to
retrieve from.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import load_settings
from app.llm.service import LLMService, LLMServiceError
from app.rag.embeddings import EmbeddingService, EmbeddingServiceError
from app.rag.rag_service import RAGService
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_rag_service() -> tuple[RAGService, VectorStore]:
    settings = load_settings()
    persist_dir = PROJECT_ROOT / settings.chroma_persist_dir

    embedding_service = EmbeddingService(settings)
    vector_store = VectorStore(persist_dir=persist_dir, collection_name=settings.chroma_collection_name)
    retriever = Retriever(embedding_service, vector_store)
    llm_service = LLMService(settings)

    return RAGService(retriever, llm_service), vector_store


def ask(rag_service: RAGService, question: str) -> None:
    try:
        result = rag_service.answer(question)
    except (LLMServiceError, EmbeddingServiceError) as exc:
        print(f"Error: {exc}\n")
        logger.exception("RAG query failed")
        return

    print(f"\nQuestion: {question}\n")
    print(f"Answer:\n{result.answer}\n")

    if result.sources:
        print("Sources:")
        for source in result.sources:
            print(f"  - {source.title} ({source.source_path}, category: {source.category})")
    else:
        print("Sources: none retrieved")
    print()


def main() -> None:
    try:
        rag_service, vector_store = build_rag_service()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    if vector_store.count() == 0:
        print(
            "Warning: the knowledge base index is empty. "
            "Run `python scripts/build_knowledge_base.py` first.\n"
        )

    if len(sys.argv) > 1:
        ask(rag_service, " ".join(sys.argv[1:]))
        return

    print("Wedora RAG test — ask a wedding-planning question (or type 'exit' to quit).\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return

        ask(rag_service, question)


if __name__ == "__main__":
    main()
