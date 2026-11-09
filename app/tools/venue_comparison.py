"""Tool: compare_venue_options."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.tools.errors import ToolInputError


@dataclass(frozen=True)
class VenueOption:
    name: str
    capacity: int
    cost: float
    amenities: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class VenueComparisonResult:
    venues: list[VenueOption]
    ranked_by_cost: list[str]
    lowest_cost_venue: str
    highest_capacity_venue: str
    best_value_venue: str
    suitable_venues: list[str]


def compare_venue_options(
    venues: list[VenueOption],
    required_capacity: int | None = None,
) -> VenueComparisonResult:
    """Compare structured venue options.

    best_value_venue is the lowest-cost venue among those meeting
    required_capacity (if given and at least one venue qualifies), otherwise
    the lowest-cost venue overall. suitable_venues lists venues meeting
    required_capacity (or all venues, if required_capacity is not given).
    """
    if not venues:
        raise ToolInputError("venues must not be empty")

    seen_names: set[str] = set()
    for venue in venues:
        if not venue.name.strip():
            raise ToolInputError("venue name must not be empty")
        if venue.name in seen_names:
            raise ToolInputError(f"duplicate venue name: '{venue.name}'")
        seen_names.add(venue.name)
        if venue.capacity <= 0:
            raise ToolInputError(f"venue '{venue.name}' capacity must be positive")
        if venue.cost < 0:
            raise ToolInputError(f"venue '{venue.name}' cost must not be negative")

    if required_capacity is not None and required_capacity <= 0:
        raise ToolInputError("required_capacity must be positive when provided")

    suitable = [venue for venue in venues if required_capacity is None or venue.capacity >= required_capacity]
    best_value_candidates = suitable if suitable else venues

    ranked_by_cost = sorted(venues, key=lambda venue: venue.cost)

    return VenueComparisonResult(
        venues=venues,
        ranked_by_cost=[venue.name for venue in ranked_by_cost],
        lowest_cost_venue=ranked_by_cost[0].name,
        highest_capacity_venue=max(venues, key=lambda venue: venue.capacity).name,
        best_value_venue=min(best_value_candidates, key=lambda venue: venue.cost).name,
        suitable_venues=[venue.name for venue in suitable],
    )
