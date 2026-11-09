"""Command-line demo for the Wedora Planning Graph (Stage 9, LangGraph).

Runs the full graph workflow: analyze requirements -> RAG/tools as needed ->
generate plan -> validate budget -> optimize/recalculate if over budget
(bounded) -> final response. Prints the node path taken, tools executed, and
the final answer.

Stage 10: in interactive mode, a single WeddingRequirementsMemory is kept for
the session, so requirements mentioned in earlier turns (budget, guest count,
etc.) carry forward automatically — e.g. state a budget, then later just say
"increase the guest count to 400" without repeating it. Memory is in-process
only and is discarded when the CLI exits (nothing is persisted to disk).

Usage:
    python scripts/planning_graph_cli.py "Plan a traditional South Indian wedding in Bangalore for 300 guests with a ₹10 lakh budget."
    python scripts/planning_graph_cli.py   # interactive mode (remembers requirements across turns)

Run scripts/build_knowledge_base.py first so RAG has something to retrieve from.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import load_settings
from app.graph.wedora_graph import WedoraPlanningGraph
from app.memory.requirements import WeddingRequirementsMemory
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ask(graph: WedoraPlanningGraph, question: str, memory: WeddingRequirementsMemory | None = None) -> None:
    result = graph.run(question, memory=memory)

    print(f"\nQuestion: {question}\n")
    print(f"Node path: {' -> '.join(result.node_log)}")

    if result.tool_call_log:
        print("Tools executed:")
        for entry in result.tool_call_log:
            print(f"  - {entry['tool_name']}({entry['arguments']})")
    else:
        print("Tools executed: none")

    print(f"Budget status: {result.budget_status} (optimization iterations: {result.optimization_count})")
    print(f"\nAnswer:\n{result.final_response}\n")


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
    graph = WedoraPlanningGraph(settings, retriever)

    if len(sys.argv) > 1:
        ask(graph, " ".join(sys.argv[1:]))
        return

    memory = WeddingRequirementsMemory()
    print("Wedora Planning Graph — ask a wedding-planning question (or type 'exit' to quit).")
    print("Requirements you mention (budget, guest count, etc.) are remembered for this session.\n")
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

        ask(graph, question, memory=memory)


if __name__ == "__main__":
    main()
