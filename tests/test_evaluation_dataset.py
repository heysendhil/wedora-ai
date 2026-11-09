from pathlib import Path

from app.evaluation.dataset import DEFAULT_DATASET_PATH, load_test_cases


def test_default_dataset_has_at_least_15_cases_covering_all_categories() -> None:
    test_cases = load_test_cases()

    assert len(test_cases) >= 15

    expected_categories = {
        "tamil_wedding",
        "south_indian_traditions",
        "wedding_planning",
        "catering",
        "decoration",
        "photography",
        "guest_management",
        "wedding_schedule",
        "wedding_checklist",
        "venues",
    }
    actual_categories = {case.expected_category for case in test_cases}
    assert expected_categories.issubset(actual_categories)


def test_every_case_has_non_empty_required_fields() -> None:
    for case in load_test_cases():
        assert case.question.strip()
        assert case.expected_category.strip()
        assert case.expected_information.strip()
        assert len(case.relevant_source_documents) >= 1


def test_relevant_source_documents_exist_in_the_knowledge_base() -> None:
    knowledge_dir = DEFAULT_DATASET_PATH.parent.parent / "knowledge"

    for case in load_test_cases():
        for source_document in case.relevant_source_documents:
            assert (knowledge_dir / source_document).is_file(), (
                f"{source_document} referenced by {case.question!r} does not exist"
            )


def test_load_test_cases_from_custom_path(tmp_path: Path) -> None:
    custom_path = tmp_path / "custom_dataset.json"
    custom_path.write_text(
        '[{"question": "Q?", "expected_category": "venues", '
        '"expected_information": "info", "relevant_source_documents": ["venues/a.md"]}]'
    )

    test_cases = load_test_cases(custom_path)

    assert len(test_cases) == 1
    assert test_cases[0].question == "Q?"
