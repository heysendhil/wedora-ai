import pytest

from app.tools.errors import ToolInputError
from app.tools.guest_capacity import calculate_guest_capacity


def test_guest_capacity_fits_in_single_sitting() -> None:
    result = calculate_guest_capacity(guest_count=250, venue_capacity=300)

    assert result.fits_in_single_sitting is True
    assert result.sittings_required == 1
    assert result.remaining_capacity == 50


def test_guest_capacity_exact_fit() -> None:
    result = calculate_guest_capacity(guest_count=300, venue_capacity=300)

    assert result.fits_in_single_sitting is True
    assert result.remaining_capacity == 0


def test_guest_capacity_requires_multiple_sittings() -> None:
    result = calculate_guest_capacity(guest_count=650, venue_capacity=300)

    assert result.fits_in_single_sitting is False
    assert result.sittings_required == 3
    assert result.remaining_capacity == 0


@pytest.mark.parametrize("guest_count,venue_capacity", [(0, 300), (-10, 300), (300, 0), (300, -10)])
def test_guest_capacity_rejects_non_positive_inputs(guest_count: int, venue_capacity: int) -> None:
    with pytest.raises(ToolInputError):
        calculate_guest_capacity(guest_count, venue_capacity)
