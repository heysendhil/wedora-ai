"""Command-line demo for Wedora's LLM tool-calling (Stage 7).

Lets the LLM decide whether a wedding-planning tool is needed, executes any
requested tools, and prints the final answer along with a trace of which
tools were selected and what they returned.

Usage:
    python scripts/tool_calling_cli.py "I have 300 guests and ₹10 lakh. Create a wedding budget."
    python scripts/tool_calling_cli.py   # interactive mode
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import load_settings
from app.llm.tool_calling import ToolCallingLLMService, ToolCallingServiceError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def ask(service: ToolCallingLLMService, question: str) -> None:
    try:
        result = service.run(question)
    except ToolCallingServiceError as exc:
        print(f"Error: {exc}\n")
        return

    print(f"\nQuestion: {question}\n")

    if result.tool_calls:
        print("Tools used:")
        for entry in result.tool_calls:
            status = "OK" if entry.succeeded else f"ERROR: {entry.error}"
            print(f"  - {entry.tool_name}({entry.arguments}) -> {status}")
    else:
        print("Tools used: none")

    print(f"\nAnswer:\n{result.answer}\n")


def main() -> None:
    try:
        settings = load_settings()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    service = ToolCallingLLMService(settings)

    if len(sys.argv) > 1:
        ask(service, " ".join(sys.argv[1:]))
        return

    print("Wedora tool-calling demo — ask a wedding-planning question (or type 'exit' to quit).\n")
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

        ask(service, question)


if __name__ == "__main__":
    main()
