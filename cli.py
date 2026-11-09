"""Wedora command-line chat interface (Stage 2).

A simple console chat loop for asking Wedora wedding-planning questions,
backed directly by the Gemini LLM service. No RAG, tools, agents, or
LangGraph yet.
"""

from __future__ import annotations

import logging
import sys

from app.config.settings import load_settings
from app.llm.service import LLMService, LLMServiceError

SYSTEM_PROMPT = (
    "You are Wedora, an intelligent and friendly wedding planning assistant. "
    "Give practical, specific wedding-planning advice based on whatever budget, "
    "guest count, location, style, and other details the user shares."
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run_chat(service: LLMService) -> None:
    """Run an interactive chat loop until the user exits."""
    print("Wedora — Your Intelligent Wedding Planning Assistant")
    print("Ask a wedding-planning question (or type 'exit' to quit).\n")

    history: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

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

        history.append({"role": "user", "content": question})

        try:
            answer = service.get_response(history)
        except LLMServiceError as exc:
            print(f"Sorry, something went wrong: {exc}\n")
            logger.exception("LLM request failed")
            history.pop()  # don't keep the failed turn in context
            continue

        history.append({"role": "assistant", "content": answer})
        print(f"\nWedora: {answer}\n")


def main() -> None:
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    service = LLMService(settings)
    run_chat(service)


if __name__ == "__main__":
    main()
