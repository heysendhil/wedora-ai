"""Tool: calculate_travel_cost.

Distance lookup sits behind a small Protocol so a real routing/maps API can
be plugged in later without changing calculate_travel_cost's signature. No
such API is configured yet, so MockDistanceProvider (deterministic demo data)
is used by default.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

from app.tools.errors import ToolExecutionError, ToolInputError

# A handful of illustrative example routes. Not real-world distances.
_KNOWN_ROUTES_KM: dict[frozenset[str], float] = {
    frozenset({"chennai", "bangalore"}): 350.0,
    frozenset({"chennai", "madurai"}): 460.0,
    frozenset({"chennai", "coimbatore"}): 500.0,
    frozenset({"bangalore", "hyderabad"}): 570.0,
    frozenset({"delhi", "agra"}): 230.0,
    frozenset({"mumbai", "pune"}): 150.0,
}


@dataclass(frozen=True)
class DistanceLookupResult:
    distance_km: float
    source: str


class DistanceProvider(Protocol):
    def get_distance_km(self, origin: str, destination: str) -> DistanceLookupResult: ...


class MockDistanceProvider:
    """Demo distance provider: a small known-route table, with a deterministic
    illustrative estimate for any other origin/destination pair. Not real
    routing data — swap in a real maps/distance API for production use.
    """

    def get_distance_km(self, origin: str, destination: str) -> DistanceLookupResult:
        key = frozenset({origin.strip().lower(), destination.strip().lower()})
        if key in _KNOWN_ROUTES_KM:
            return DistanceLookupResult(distance_km=_KNOWN_ROUTES_KM[key], source="mock_demo_lookup")

        digest = hashlib.sha256("|".join(sorted(key)).encode("utf-8")).hexdigest()
        estimated_km = 50.0 + (int(digest[:8], 16) % 8501) / 10.0  # illustrative: ~50-900 km
        return DistanceLookupResult(distance_km=round(estimated_km, 1), source="mock_demo_estimate")


@dataclass(frozen=True)
class TravelCostEstimate:
    origin: str
    destination: str
    distance_km: float
    number_of_travelers: int
    cost_per_km_per_traveler: float
    total_cost: float
    data_source: str


def calculate_travel_cost(
    origin: str,
    destination: str,
    number_of_travelers: int,
    cost_per_km_per_traveler: float,
    provider: DistanceProvider | None = None,
) -> TravelCostEstimate:
    """Estimate total travel cost for a group between two locations."""
    if not origin.strip():
        raise ToolInputError("origin must not be empty")
    if not destination.strip():
        raise ToolInputError("destination must not be empty")
    if origin.strip().lower() == destination.strip().lower():
        raise ToolInputError("origin and destination must be different")
    if number_of_travelers <= 0:
        raise ToolInputError("number_of_travelers must be a positive integer")
    if cost_per_km_per_traveler <= 0:
        raise ToolInputError("cost_per_km_per_traveler must be a positive number")

    active_provider = provider or MockDistanceProvider()

    try:
        lookup = active_provider.get_distance_km(origin, destination)
    except Exception as exc:
        raise ToolExecutionError(
            f"Failed to determine distance between '{origin}' and '{destination}': {exc}"
        ) from exc

    total_cost = round(lookup.distance_km * cost_per_km_per_traveler * number_of_travelers, 2)

    return TravelCostEstimate(
        origin=origin,
        destination=destination,
        distance_km=lookup.distance_km,
        number_of_travelers=number_of_travelers,
        cost_per_km_per_traveler=cost_per_km_per_traveler,
        total_cost=total_cost,
        data_source=lookup.source,
    )
