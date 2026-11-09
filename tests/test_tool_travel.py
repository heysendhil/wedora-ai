import pytest

from app.tools.errors import ToolExecutionError, ToolInputError
from app.tools.travel import DistanceLookupResult, calculate_travel_cost


class _FakeProvider:
    def get_distance_km(self, origin: str, destination: str) -> DistanceLookupResult:
        return DistanceLookupResult(distance_km=100.0, source="fake_provider")


class _FailingProvider:
    def get_distance_km(self, origin: str, destination: str) -> DistanceLookupResult:
        raise RuntimeError("provider unavailable")


def test_calculate_travel_cost_uses_known_route_from_mock_provider() -> None:
    result = calculate_travel_cost(
        origin="Chennai",
        destination="Bangalore",
        number_of_travelers=10,
        cost_per_km_per_traveler=2.0,
    )

    assert result.distance_km == 350.0
    assert result.data_source == "mock_demo_lookup"
    assert result.total_cost == pytest.approx(350.0 * 2.0 * 10)


def test_calculate_travel_cost_falls_back_to_estimate_for_unknown_route() -> None:
    result = calculate_travel_cost(
        origin="Nowhereville",
        destination="Somewhereton",
        number_of_travelers=5,
        cost_per_km_per_traveler=1.5,
    )

    assert result.data_source == "mock_demo_estimate"
    assert result.distance_km > 0
    assert result.total_cost == pytest.approx(result.distance_km * 1.5 * 5)


def test_calculate_travel_cost_uses_injected_provider() -> None:
    result = calculate_travel_cost(
        origin="A",
        destination="B",
        number_of_travelers=2,
        cost_per_km_per_traveler=10.0,
        provider=_FakeProvider(),
    )

    assert result.distance_km == 100.0
    assert result.data_source == "fake_provider"
    assert result.total_cost == 2000.0


def test_calculate_travel_cost_wraps_provider_failures() -> None:
    with pytest.raises(ToolExecutionError):
        calculate_travel_cost(
            origin="A",
            destination="B",
            number_of_travelers=1,
            cost_per_km_per_traveler=1.0,
            provider=_FailingProvider(),
        )


@pytest.mark.parametrize(
    "origin,destination,travelers,cost_per_km",
    [
        ("", "Bangalore", 1, 1.0),
        ("Chennai", "", 1, 1.0),
        ("Chennai", "Chennai", 1, 1.0),
        ("Chennai", "Bangalore", 0, 1.0),
        ("Chennai", "Bangalore", -1, 1.0),
        ("Chennai", "Bangalore", 1, 0),
        ("Chennai", "Bangalore", 1, -1.0),
    ],
)
def test_calculate_travel_cost_rejects_invalid_input(
    origin: str, destination: str, travelers: int, cost_per_km: float
) -> None:
    with pytest.raises(ToolInputError):
        calculate_travel_cost(origin, destination, travelers, cost_per_km)
