"""Command-line demo for the Wedora Planning Agent (Stage 8).

The agent decides for itself whether the knowledge base (RAG), wedding-planning
tools, both, or neither are needed to answer a question, then combines
whatever it retrieves/computes into one final answer.

Usage:
    python scripts/planning_agent_cli.py "Plan a traditional South Indian wedding in Bangalore for 300 guests with a ₹10 lakh budget."
    python scripts/planning_agent_cli.py   # interactive mode

Run scripts/build_knowledge_base.py first so RAG has something to retrieve from.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents.planning_agent import AgentServiceError, WedoraPlanningAgent
from app.config.settings import load_settings
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ask(agent: WedoraPlanningAgent, question: str) -> None:
    try:
        result = agent.plan(question)
    except AgentServiceError as exc:
        print(f"Error: {exc}\n")
        return

    print(f"\nQuestion: {question}\n")

    if result.tool_calls:
        print("Tools/knowledge-base calls used:")
        for entry in result.tool_calls:
            print(f"  - {entry.tool_name}({entry.arguments})")
    else:
        print("Tools/knowledge-base calls used: none")

    print(f"\nAnswer:\n{result.answer}\n")


def main() -> None:
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    persist_dir = PROJECT_ROOT / settings.chroma_persist_dir
    vector_store = VectorStore(persist_dir=persist_dir, collection_name=settings.chroma_collection_name)
    if vector_store.count() == 0:
        print(
            "Warning: the knowledge base index is empty. "
            "Run `python scripts/build_knowledge_base.py` first for RAG-backed questions.\n"
        )

    retriever = Retriever(EmbeddingService(settings), vector_store)
    agent = WedoraPlanningAgent(settings, retriever)

    if len(sys.argv) > 1:
        ask(agent, " ".join(sys.argv[1:]))
        return

    print("Wedora Planning Agent — ask a wedding-planning question (or type 'exit' to quit).\n")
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

        ask(agent, question)


if __name__ == "__main__":
    main()
