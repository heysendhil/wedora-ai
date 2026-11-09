"""Data model for Wedora's Stage 13 evaluation suite.

An EvalCase documents one evaluation test: what's being checked, the input
that drives it, the expected outcome, and how to grade it.

requires_live_api marks cases that need a real GOOGLE_API_KEY to execute
(they exercise the LLM's own decisions — tool selection, RAG usage, response
grounding). Those are skipped, not failed, when no key is configured, so the
report still runs and stays honest about what it could and couldn't check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_EVAL_CASES_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "evaluation" / "wedora_evaluation_cases.json"
)

VALID_CATEGORIES = {"rag", "tool_calling", "agent", "langgraph", "calculations"}
VALID_EVALUATION_METHODS = {"deterministic", "llm_judge"}


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    subcategory: str
    description: str
    expected_behavior: str
    evaluation_criteria: str
    evaluation_method: str = "deterministic"
    requires_live_api: bool = False
    expected_tool: str | None = None
    expected_source: list[str] | None = None
    input: dict[str, Any] = field(default_factory=dict)
    expected: dict[str, Any] = field(default_factory=dict)


def load_eval_cases(path: Path = DEFAULT_EVAL_CASES_PATH) -> list[EvalCase]:
    """Load and validate the evaluation dataset."""
    raw_cases = json.loads(path.read_text(encoding="utf-8"))

    cases = [
        EvalCase(
            id=raw["id"],
            category=raw["category"],
            subcategory=raw["subcategory"],
            description=raw["description"],
            expected_behavior=raw["expected_behavior"],
            evaluation_criteria=raw["evaluation_criteria"],
            evaluation_method=raw.get("evaluation_method", "deterministic"),
            requires_live_api=raw.get("requires_live_api", False),
            expected_tool=raw.get("expected_tool"),
            expected_source=raw.get("expected_source"),
            input=raw.get("input", {}),
            expected=raw.get("expected", {}),
        )
        for raw in raw_cases
    ]

    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case ids in evaluation dataset")
    for case in cases:
        if case.category not in VALID_CATEGORIES:
            raise ValueError(f"{case.id}: unknown category '{case.category}'")
        if case.evaluation_method not in VALID_EVALUATION_METHODS:
            raise ValueError(f"{case.id}: unknown evaluation_method '{case.evaluation_method}'")

    return cases
