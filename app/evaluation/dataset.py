"""Loads the RAG retrieval test dataset (data/evaluation/rag_test_questions.json)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "evaluation" / "rag_test_questions.json"
)


@dataclass(frozen=True)
class RetrievalTestCase:
    """One test question with what a correct retrieval should look like."""

    question: str
    expected_category: str
    expected_information: str
    relevant_source_documents: list[str]


def load_test_cases(path: Path = DEFAULT_DATASET_PATH) -> list[RetrievalTestCase]:
    """Load the JSON test dataset into a list of RetrievalTestCase objects."""
    raw_cases = json.loads(path.read_text(encoding="utf-8"))

    return [
        RetrievalTestCase(
            question=case["question"],
            expected_category=case["expected_category"],
            expected_information=case["expected_information"],
            relevant_source_documents=case["relevant_source_documents"],
        )
        for case in raw_cases
    ]
