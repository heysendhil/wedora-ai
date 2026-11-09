import pytest

from app.tools.errors import ToolInputError
from app.tools.venue_comparison import VenueOption, compare_venue_options


def test_compare_venue_options_ranks_by_cost() -> None:
    venues = [
        VenueOption(name="Grand Hall", capacity=400, cost=200_000),
        VenueOption(name="Community Hall", capacity=200, cost=80_000),
        VenueOption(name="Resort", capacity=300, cost=350_000),
    ]

    result = compare_venue_options(venues)

    assert result.ranked_by_cost == ["Community Hall", "Grand Hall", "Resort"]
    assert result.lowest_cost_venue == "Community Hall"
    assert result.highest_capacity_venue == "Grand Hall"


def test_compare_venue_options_best_value_respects_required_capacity() -> None:
    venues = [
        VenueOption(name="Grand Hall", capacity=400, cost=200_000),
        VenueOption(name="Community Hall", capacity=200, cost=80_000),
    ]

    result = compare_venue_options(venues, required_capacity=300)

    assert result.suitable_venues == ["Grand Hall"]
    assert result.best_value_venue == "Grand Hall"


def test_compare_venue_options_falls_back_to_overall_lowest_cost_when_none_suitable() -> None:
    venues = [
        VenueOption(name="Grand Hall", capacity=400, cost=200_000),
        VenueOption(name="Community Hall", capacity=200, cost=80_000),
    ]

    result = compare_venue_options(venues, required_capacity=1000)

    assert result.suitable_venues == []
    assert result.best_value_venue == "Community Hall"


def test_compare_venue_options_rejects_empty_list() -> None:
    with pytest.raises(ToolInputError):
        compare_venue_options([])


def test_compare_venue_options_rejects_duplicate_names() -> None:
    venues = [
        VenueOption(name="Hall A", capacity=200, cost=100_000),
        VenueOption(name="Hall A", capacity=300, cost=150_000),
    ]
    with pytest.raises(ToolInputError):
        compare_venue_options(venues)


def test_compare_venue_options_rejects_non_positive_capacity() -> None:
    with pytest.raises(ToolInputError):
        compare_venue_options([VenueOption(name="Hall A", capacity=0, cost=100_000)])


def test_compare_venue_options_rejects_negative_cost() -> None:
    with pytest.raises(ToolInputError):
        compare_venue_options([VenueOption(name="Hall A", capacity=200, cost=-1)])


def test_compare_venue_options_rejects_non_positive_required_capacity() -> None:
    venues = [VenueOption(name="Hall A", capacity=200, cost=100_000)]
    with pytest.raises(ToolInputError):
        compare_venue_options(venues, required_capacity=0)
