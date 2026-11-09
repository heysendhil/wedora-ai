import pytest

from app.tools.budget import DEFAULT_CATEGORY_PERCENTAGES, calculate_wedding_budget
from app.tools.errors import ToolInputError


def test_calculate_wedding_budget_uses_default_percentages_when_not_given() -> None:
    result = calculate_wedding_budget(100_000)

    assert result.total_budget == 100_000
    assert {alloc.category for alloc in result.allocations} == set(DEFAULT_CATEGORY_PERCENTAGES)
    assert sum(alloc.amount for alloc in result.allocations) == pytest.approx(100_000, rel=1e-6)


def test_calculate_wedding_budget_uses_custom_percentages() -> None:
    result = calculate_wedding_budget(
        200_000,
        category_percentages={"venue": 50.0, "catering": 50.0},
    )

    amounts = {alloc.category: alloc.amount for alloc in result.allocations}
    assert amounts == {"venue": 100_000.0, "catering": 100_000.0}


def test_calculate_wedding_budget_supports_arbitrary_custom_categories() -> None:
    result = calculate_wedding_budget(
        50_000,
        category_percentages={"entertainment": 60.0, "flowers": 40.0},
    )

    assert {alloc.category for alloc in result.allocations} == {"entertainment", "flowers"}


def test_calculate_wedding_budget_rejects_non_positive_total() -> None:
    with pytest.raises(ToolInputError):
        calculate_wedding_budget(0)

    with pytest.raises(ToolInputError):
        calculate_wedding_budget(-100)


def test_calculate_wedding_budget_rejects_empty_percentages() -> None:
    with pytest.raises(ToolInputError):
        calculate_wedding_budget(100_000, category_percentages={})


def test_calculate_wedding_budget_rejects_percentages_not_summing_to_100() -> None:
    with pytest.raises(ToolInputError):
        calculate_wedding_budget(100_000, category_percentages={"venue": 50.0, "catering": 40.0})


def test_calculate_wedding_budget_rejects_negative_percentage() -> None:
    with pytest.raises(ToolInputError):
        calculate_wedding_budget(100_000, category_percentages={"venue": -10.0, "catering": 110.0})


def test_calculate_wedding_budget_rejects_blank_category_name() -> None:
    with pytest.raises(ToolInputError):
        calculate_wedding_budget(100_000, category_percentages={"  ": 100.0})
