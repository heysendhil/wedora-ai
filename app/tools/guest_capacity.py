"""Tool: calculate_guest_capacity."""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.tools.errors import ToolInputError


@dataclass(frozen=True)
class GuestCapacityResult:
    guest_count: int
    venue_capacity: int
    fits_in_single_sitting: bool
    sittings_required: int
    remaining_capacity: int


def calculate_guest_capacity(guest_count: int, venue_capacity: int) -> GuestCapacityResult:
    """Determine whether guest_count fits within venue_capacity in one sitting,
    and if not, how many sittings (serving rounds) would be needed.
    """
    if guest_count <= 0:
        raise ToolInputError("guest_count must be a positive integer")
    if venue_capacity <= 0:
        raise ToolInputError("venue_capacity must be a positive integer")

    sittings_required = math.ceil(guest_count / venue_capacity)
    fits_in_single_sitting = sittings_required == 1
    remaining_capacity = venue_capacity - guest_count if fits_in_single_sitting else 0

    return GuestCapacityResult(
        guest_count=guest_count,
        venue_capacity=venue_capacity,
        fits_in_single_sitting=fits_in_single_sitting,
        sittings_required=sittings_required,
        remaining_capacity=remaining_capacity,
    )
