"""Tool: calculate_catering_cost."""

from __future__ import annotations

from dataclasses import dataclass

from app.tools.errors import ToolInputError


@dataclass(frozen=True)
class CateringCostEstimate:
    guest_count: int
    cost_per_guest: float
    number_of_meal_events: int
    cost_per_event: float
    total_cost: float


def calculate_catering_cost(
    guest_count: int,
    cost_per_guest: float,
    number_of_meal_events: int,
) -> CateringCostEstimate:
    """Estimate total catering cost across one or more meal events (e.g. wedding
    lunch and a separate reception dinner), each serving the full guest count.
    """
    if guest_count <= 0:
        raise ToolInputError("guest_count must be a positive integer")
    if cost_per_guest <= 0:
        raise ToolInputError("cost_per_guest must be a positive number")
    if number_of_meal_events <= 0:
        raise ToolInputError("number_of_meal_events must be a positive integer")

    cost_per_event = round(guest_count * cost_per_guest, 2)
    total_cost = round(cost_per_event * number_of_meal_events, 2)

    return CateringCostEstimate(
        guest_count=guest_count,
        cost_per_guest=cost_per_guest,
        number_of_meal_events=number_of_meal_events,
        cost_per_event=cost_per_event,
        total_cost=total_cost,
    )
