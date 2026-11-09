"""Ingestion pipeline for the Wedora knowledge base.

Loads every document under data/knowledge/, splits it into chunks, embeds the
chunks with Gemini, and stores them in the persistent Chroma vector store.
Run this once after `pip install -r requirements.txt` and again any time the
contents of data/knowledge/ change.

Usage:
    python scripts/build_knowledge_base.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import load_settings
from app.rag.chunker import chunk_documents
from app.rag.embeddings import EmbeddingService
from app.rag.loader import load_documents
from app.rag.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    knowledge_dir = PROJECT_ROOT / settings.knowledge_base_dir
    persist_dir = PROJECT_ROOT / settings.chroma_persist_dir

    documents = load_documents(knowledge_dir)
    if not documents:
        print(f"No documents found under {knowledge_dir}. Nothing to index.")
        return

    chunks = chunk_documents(documents)

    embedding_service = EmbeddingService(settings)
    embeddings = embedding_service.embed_texts([chunk.content for chunk in chunks])

    vector_store = VectorStore(persist_dir=persist_dir, collection_name=settings.chroma_collection_name)
    vector_store.add_chunks(chunks, embeddings)

    print(f"Indexed {len(documents)} document(s) into {len(chunks)} chunk(s).")
    print(f"Vector store ('{settings.chroma_collection_name}') now contains {vector_store.count()} chunk(s).")


if __name__ == "__main__":
    main()
