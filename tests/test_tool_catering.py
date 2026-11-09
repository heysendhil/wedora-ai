import pytest

from app.tools.catering import calculate_catering_cost
from app.tools.errors import ToolInputError


def test_calculate_catering_cost_single_meal_event() -> None:
    result = calculate_catering_cost(guest_count=300, cost_per_guest=500, number_of_meal_events=1)

    assert result.cost_per_event == 150_000.0
    assert result.total_cost == 150_000.0


def test_calculate_catering_cost_multiple_meal_events() -> None:
    result = calculate_catering_cost(guest_count=300, cost_per_guest=500, number_of_meal_events=2)

    assert result.cost_per_event == 150_000.0
    assert result.total_cost == 300_000.0


@pytest.mark.parametrize(
    "guest_count,cost_per_guest,number_of_meal_events",
    [(0, 500, 1), (-5, 500, 1), (300, 0, 1), (300, -1, 1), (300, 500, 0), (300, 500, -1)],
)
def test_calculate_catering_cost_rejects_non_positive_inputs(
    guest_count: int, cost_per_guest: float, number_of_meal_events: int
) -> None:
    with pytest.raises(ToolInputError):
        calculate_catering_cost(guest_count, cost_per_guest, number_of_meal_events)
