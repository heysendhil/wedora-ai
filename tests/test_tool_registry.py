import pytest

from app.tools.errors import ToolInputError
from app.tools.registry import TOOL_HANDLERS, execute_tool
from app.tools.schemas import TOOL_SCHEMAS


def test_schema_and_handler_names_match_exactly() -> None:
    schema_names = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    assert schema_names == set(TOOL_HANDLERS)


def test_execute_tool_rejects_unknown_tool_name() -> None:
    with pytest.raises(ToolInputError, match="Unknown tool"):
        execute_tool("delete_all_files", {})


def test_calculate_wedding_budget_via_registry() -> None:
    result = execute_tool("calculate_wedding_budget", {"total_budget": 1_000_000})

    assert result["total_budget"] == 1_000_000
    assert sum(a["amount"] for a in result["allocations"]) == pytest.approx(1_000_000)


def test_calculate_wedding_budget_rejects_missing_required_field() -> None:
    with pytest.raises(ToolInputError, match="total_budget"):
        execute_tool("calculate_wedding_budget", {})


def test_calculate_wedding_budget_rejects_wrong_type() -> None:
    with pytest.raises(ToolInputError):
        execute_tool("calculate_wedding_budget", {"total_budget": "a lot"})


def test_calculate_catering_cost_via_registry() -> None:
    result = execute_tool(
        "calculate_catering_cost",
        {"guest_count": 300, "cost_per_guest": 500, "number_of_meal_events": 2},
    )

    assert result["total_cost"] == 300_000.0


def test_calculate_catering_cost_accepts_whole_number_floats() -> None:
    result = execute_tool(
        "calculate_catering_cost",
        {"guest_count": 300.0, "cost_per_guest": 500, "number_of_meal_events": 1.0},
    )

    assert result["guest_count"] == 300


def test_calculate_catering_cost_rejects_fractional_guest_count() -> None:
    with pytest.raises(ToolInputError):
        execute_tool(
            "calculate_catering_cost",
            {"guest_count": 300.5, "cost_per_guest": 500, "number_of_meal_events": 1},
        )


def test_calculate_guest_capacity_via_registry() -> None:
    result = execute_tool("calculate_guest_capacity", {"guest_count": 300, "venue_capacity": 250})

    assert result["sittings_required"] == 2


def test_create_wedding_schedule_via_registry() -> None:
    result = execute_tool(
        "create_wedding_schedule",
        {
            "wedding_duration_days": 1,
            "events": [
                {"name": "Muhurtham", "day": 1, "duration_minutes": 30, "preferred_start_time": "07:00"},
                {"name": "Lunch", "day": 1, "duration_minutes": 60},
            ],
        },
    )

    assert result["events"][0]["name"] == "Muhurtham"
    assert result["events"][0]["start_time"] == "07:00:00"
    assert result["events"][1]["start_time"] == "07:30:00"


def test_create_wedding_schedule_rejects_bad_time_format() -> None:
    with pytest.raises(ToolInputError, match="HH:MM"):
        execute_tool(
            "create_wedding_schedule",
            {
                "wedding_duration_days": 1,
                "events": [{"name": "Muhurtham", "day": 1, "duration_minutes": 30, "preferred_start_time": "7am"}],
            },
        )


def test_create_wedding_schedule_rejects_empty_events() -> None:
    with pytest.raises(ToolInputError):
        execute_tool("create_wedding_schedule", {"wedding_duration_days": 1, "events": []})


def test_create_shopping_list_via_registry() -> None:
    result = execute_tool(
        "create_shopping_list",
        {"items": [{"event": "Nalangu", "item": "Coconuts", "quantity": 10}]},
    )

    assert result["total_quantity_by_item"] == {"Coconuts": 10}


def test_compare_venue_options_via_registry() -> None:
    result = execute_tool(
        "compare_venue_options",
        {
            "venues": [
                {"name": "Grand Hall", "capacity": 400, "cost": 200_000},
                {"name": "Community Hall", "capacity": 200, "cost": 80_000},
            ],
            "required_capacity": 300,
        },
    )

    assert result["best_value_venue"] == "Grand Hall"
    assert result["suitable_venues"] == ["Grand Hall"]


def test_calculate_travel_cost_via_registry() -> None:
    result = execute_tool(
        "calculate_travel_cost",
        {
            "origin": "Chennai",
            "destination": "Bangalore",
            "number_of_travelers": 10,
            "cost_per_km_per_traveler": 2.0,
        },
    )

    assert result["distance_km"] == 350.0
    assert result["total_cost"] == pytest.approx(7000.0)


def test_check_weather_via_registry() -> None:
    result = execute_tool("check_weather", {"location": "Chennai", "forecast_date": "2026-12-05"})

    assert result["location"] == "Chennai"
    assert result["date"] == "2026-12-05"


def test_check_weather_rejects_bad_date_format() -> None:
    with pytest.raises(ToolInputError, match="YYYY-MM-DD"):
        execute_tool("check_weather", {"location": "Chennai", "forecast_date": "05/12/2026"})
