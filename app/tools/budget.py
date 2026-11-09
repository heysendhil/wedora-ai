"""Tool: calculate_wedding_budget.

Splits a total wedding budget across configurable categories. The category
list and their percentages are always supplied (or defaulted) by the caller —
there is no single hard-coded universal allocation baked into the logic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.tools.errors import ToolInputError

# An illustrative default split, used only when the caller doesn't supply
# their own category_percentages. Fully overridable per call.
DEFAULT_CATEGORY_PERCENTAGES: dict[str, float] = {
    "venue": 18.0,
    "catering": 32.0,
    "decoration": 10.0,
    "photography": 7.0,
    "attire": 9.0,
    "transportation": 5.0,
    "invitations": 4.0,
    "accommodation": 6.0,
    "miscellaneous": 9.0,
}


@dataclass(frozen=True)
class BudgetCategoryAllocation:
    category: str
    percentage: float
    amount: float


@dataclass(frozen=True)
class BudgetBreakdown:
    total_budget: float
    allocations: list[BudgetCategoryAllocation]


def calculate_wedding_budget(
    total_budget: float,
    category_percentages: dict[str, float] | None = None,
) -> BudgetBreakdown:
    """Allocate total_budget across categories according to category_percentages.

    category_percentages maps category name -> percentage of the total (0-100)
    and must sum to 100 (within a small tolerance). If omitted, an illustrative
    default split is used, but callers are expected to supply their own
    categories/percentages for a real budget.
    """
    if total_budget <= 0:
        raise ToolInputError("total_budget must be a positive number")

    percentages = category_percentages if category_percentages is not None else DEFAULT_CATEGORY_PERCENTAGES

    if not percentages:
        raise ToolInputError("category_percentages must not be empty")

    for category, percentage in percentages.items():
        if not category or not category.strip():
            raise ToolInputError("category names must not be empty")
        if percentage < 0:
            raise ToolInputError(f"percentage for '{category}' must not be negative")

    total_percentage = sum(percentages.values())
    if not math.isclose(total_percentage, 100.0, abs_tol=0.5):
        raise ToolInputError(f"category_percentages must sum to 100 (got {total_percentage:.2f})")

    allocations = [
        BudgetCategoryAllocation(
            category=category,
            percentage=percentage,
            amount=round(total_budget * percentage / 100, 2),
        )
        for category, percentage in percentages.items()
    ]

    return BudgetBreakdown(total_budget=total_budget, allocations=allocations)
