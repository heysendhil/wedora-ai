from pathlib import Path

import pytest

from app.evaluation.eval_case import DEFAULT_EVAL_CASES_PATH, VALID_CATEGORIES, load_eval_cases

REQUIRED_SUBCATEGORIES = {
    ("rag", "retrieval_relevance"),
    ("rag", "source_correctness"),
    ("rag", "grounded_responses"),
    ("tool_calling", "correct_tool_selection"),
    ("tool_calling", "correct_arguments"),
    ("tool_calling", "correct_execution"),
    ("agent", "appropriate_reasoning_path"),
    ("agent", "correct_rag_usage"),
    ("agent", "correct_tool_usage"),
    ("langgraph", "routing"),
    ("langgraph", "optimization_loop"),
    ("langgraph", "termination"),
    ("calculations", "budget"),
    ("calculations", "catering"),
    ("calculations", "guest_capacity"),
    ("calculations", "travel_cost"),
}


def test_default_dataset_has_at_least_25_cases() -> None:
    assert len(load_eval_cases()) >= 25


def test_default_dataset_covers_every_required_subcategory() -> None:
    cases = load_eval_cases()
    actual = {(case.category, case.subcategory) for case in cases}

    missing = REQUIRED_SUBCATEGORIES - actual
    assert not missing, f"missing required subcategories: {missing}"


def test_every_case_has_required_fields_populated() -> None:
    for case in load_eval_cases():
        assert case.id.strip()
        assert case.category in VALID_CATEGORIES
        assert case.description.strip()
        assert case.expected_behavior.strip()
        assert case.evaluation_criteria.strip()
        assert case.evaluation_method in {"deterministic", "llm_judge"}


def test_case_ids_are_unique() -> None:
    cases = load_eval_cases()
    ids = [case.id for case in cases]
    assert len(ids) == len(set(ids))


def test_llm_judge_cases_require_live_api() -> None:
    for case in load_eval_cases():
        if case.evaluation_method == "llm_judge":
            assert case.requires_live_api, f"{case.id}: llm_judge cases must require a live API"


def test_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    bad_dataset = tmp_path / "bad.json"
    bad_dataset.write_text(
        '[{"id": "dup", "category": "calculations", "subcategory": "budget", "description": "d", '
        '"expected_behavior": "e", "evaluation_criteria": "c"}, '
        '{"id": "dup", "category": "calculations", "subcategory": "budget", "description": "d", '
        '"expected_behavior": "e", "evaluation_criteria": "c"}]'
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_eval_cases(bad_dataset)


def test_rejects_unknown_category(tmp_path: Path) -> None:
    bad_dataset = tmp_path / "bad.json"
    bad_dataset.write_text(
        '[{"id": "x", "category": "not_a_real_category", "subcategory": "budget", "description": "d", '
        '"expected_behavior": "e", "evaluation_criteria": "c"}]'
    )

    with pytest.raises(ValueError, match="unknown category"):
        load_eval_cases(bad_dataset)


def test_default_path_points_at_the_real_dataset_file() -> None:
    assert DEFAULT_EVAL_CASES_PATH.name == "wedora_evaluation_cases.json"
    assert DEFAULT_EVAL_CASES_PATH.is_file()
