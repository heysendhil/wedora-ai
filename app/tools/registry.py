"""Tool registry: validates LLM-provided arguments and safely dispatches to
Wedora's typed tool functions.

Dispatch is a lookup in a fixed dict keyed by tool name (TOOL_HANDLERS) — never
getattr/eval on an LLM-provided string — so an unrecognized or malicious tool
name simply fails with ToolInputError rather than executing arbitrary code.
"""

from __future__ import annotations

import dataclasses
from datetime import date, datetime, time
from typing import Any, Callable

from app.tools.budget import calculate_wedding_budget
from app.tools.catering import calculate_catering_cost
from app.tools.errors import ToolInputError
from app.tools.guest_capacity import calculate_guest_capacity
from app.tools.schedule import ScheduleEventInput, create_wedding_schedule
from app.tools.schemas import TOOL_SCHEMAS
from app.tools.shopping_list import ShoppingListItemInput, create_shopping_list
from app.tools.travel import calculate_travel_cost
from app.tools.venue_comparison import VenueOption, compare_venue_options
from app.tools.weather import check_weather

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


# ---- argument validation helpers -------------------------------------------------


def _require(arguments: dict[str, Any], key: str, expected_types: tuple[type, ...], tool_name: str) -> Any:
    if key not in arguments or arguments[key] is None:
        raise ToolInputError(f"{tool_name}: missing required argument '{key}'")
    value = arguments[key]
    if not isinstance(value, expected_types):
        raise ToolInputError(
            f"{tool_name}: argument '{key}' must be of type {expected_types}, got {type(value).__name__}"
        )
    return value


def _optional(arguments: dict[str, Any], key: str, expected_types: tuple[type, ...], tool_name: str) -> Any:
    if key not in arguments or arguments[key] is None:
        return None
    value = arguments[key]
    if not isinstance(value, expected_types):
        raise ToolInputError(
            f"{tool_name}: argument '{key}' must be of type {expected_types}, got {type(value).__name__}"
        )
    return value


def _as_int(value: Any, key: str, tool_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolInputError(f"{tool_name}: argument '{key}' must be an integer, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise ToolInputError(f"{tool_name}: argument '{key}' must be a whole number, got {value!r}")
    return int(value)


def _as_number(value: Any, key: str, tool_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolInputError(f"{tool_name}: argument '{key}' must be a number, got {value!r}")
    return value


def _parse_time(value: str, key: str, tool_name: str) -> time:
    try:
        return datetime.strptime(value, "%H:%M").time()
    except ValueError as exc:
        raise ToolInputError(f"{tool_name}: argument '{key}' must be an 'HH:MM' time string, got {value!r}") from exc


def _parse_date(value: str, key: str, tool_name: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ToolInputError(
            f"{tool_name}: argument '{key}' must be an ISO date string 'YYYY-MM-DD', got {value!r}"
        ) from exc


def _serialize(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _serialize(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]
    if isinstance(value, dict):
        return {key: _serialize(item) for key, item in value.items()}
    return value


# ---- per-tool handlers ------------------------------------------------------------


def _handle_calculate_wedding_budget(arguments: dict[str, Any]) -> dict[str, Any]:
    tool_name = "calculate_wedding_budget"
    total_budget = _as_number(_require(arguments, "total_budget", (int, float), tool_name), "total_budget", tool_name)

    category_percentages_raw = _optional(arguments, "category_percentages", (dict,), tool_name)
    category_percentages: dict[str, float] | None = None
    if category_percentages_raw is not None:
        category_percentages = {}
        for category, percentage in category_percentages_raw.items():
            if not isinstance(category, str):
                raise ToolInputError(f"{tool_name}: category_percentages keys must be strings")
            category_percentages[category] = _as_number(percentage, f"category_percentages.{category}", tool_name)

    result = calculate_wedding_budget(total_budget, category_percentages)
    return _serialize(result)


def _handle_calculate_catering_cost(arguments: dict[str, Any]) -> dict[str, Any]:
    tool_name = "calculate_catering_cost"
    guest_count = _as_int(_require(arguments, "guest_count", (int, float), tool_name), "guest_count", tool_name)
    cost_per_guest = _as_number(
        _require(arguments, "cost_per_guest", (int, float), tool_name), "cost_per_guest", tool_name
    )
    number_of_meal_events = _as_int(
        _require(arguments, "number_of_meal_events", (int, float), tool_name), "number_of_meal_events", tool_name
    )

    result = calculate_catering_cost(guest_count, cost_per_guest, number_of_meal_events)
    return _serialize(result)


def _handle_calculate_guest_capacity(arguments: dict[str, Any]) -> dict[str, Any]:
    tool_name = "calculate_guest_capacity"
    guest_count = _as_int(_require(arguments, "guest_count", (int, float), tool_name), "guest_count", tool_name)
    venue_capacity = _as_int(
        _require(arguments, "venue_capacity", (int, float), tool_name), "venue_capacity", tool_name
    )

    result = calculate_guest_capacity(guest_count, venue_capacity)
    return _serialize(result)


def _handle_create_wedding_schedule(arguments: dict[str, Any]) -> dict[str, Any]:
    tool_name = "create_wedding_schedule"
    wedding_duration_days = _as_int(
        _require(arguments, "wedding_duration_days", (int, float), tool_name), "wedding_duration_days", tool_name
    )

    events_raw = _require(arguments, "events", (list,), tool_name)
    if not events_raw:
        raise ToolInputError(f"{tool_name}: 'events' must not be empty")

    events: list[ScheduleEventInput] = []
    for index, event_raw in enumerate(events_raw):
        if not isinstance(event_raw, dict):
            raise ToolInputError(f"{tool_name}: events[{index}] must be an object")
        name = _require(event_raw, "name", (str,), tool_name)
        day = _as_int(_require(event_raw, "day", (int, float), tool_name), f"events[{index}].day", tool_name)
        duration_minutes = _as_int(
            _require(event_raw, "duration_minutes", (int, float), tool_name),
            f"events[{index}].duration_minutes",
            tool_name,
        )
        preferred_start_time_raw = _optional(event_raw, "preferred_start_time", (str,), tool_name)
        preferred_start_time = (
            _parse_time(preferred_start_time_raw, f"events[{index}].preferred_start_time", tool_name)
            if preferred_start_time_raw
            else None
        )
        events.append(
            ScheduleEventInput(name=name, day=day, duration_minutes=duration_minutes, preferred_start_time=preferred_start_time)
        )

    kwargs: dict[str, Any] = {}
    default_start_time_raw = _optional(arguments, "default_start_time", (str,), tool_name)
    if default_start_time_raw:
        kwargs["default_start_time"] = _parse_time(default_start_time_raw, "default_start_time", tool_name)

    result = create_wedding_schedule(wedding_duration_days, events, **kwargs)
    return _serialize(result)


def _handle_create_shopping_list(arguments: dict[str, Any]) -> dict[str, Any]:
    tool_name = "create_shopping_list"
    items_raw = _require(arguments, "items", (list,), tool_name)
    if not items_raw:
        raise ToolInputError(f"{tool_name}: 'items' must not be empty")

    items: list[ShoppingListItemInput] = []
    for index, item_raw in enumerate(items_raw):
        if not isinstance(item_raw, dict):
            raise ToolInputError(f"{tool_name}: items[{index}] must be an object")
        event = _require(item_raw, "event", (str,), tool_name)
        item = _require(item_raw, "item", (str,), tool_name)
        quantity = _as_int(
            _require(item_raw, "quantity", (int, float), tool_name), f"items[{index}].quantity", tool_name
        )
        items.append(ShoppingListItemInput(event=event, item=item, quantity=quantity))

    result = create_shopping_list(items)
    return _serialize(result)


def _handle_compare_venue_options(arguments: dict[str, Any]) -> dict[str, Any]:
    tool_name = "compare_venue_options"
    venues_raw = _require(arguments, "venues", (list,), tool_name)
    if not venues_raw:
        raise ToolInputError(f"{tool_name}: 'venues' must not be empty")

    venues: list[VenueOption] = []
    for index, venue_raw in enumerate(venues_raw):
        if not isinstance(venue_raw, dict):
            raise ToolInputError(f"{tool_name}: venues[{index}] must be an object")
        name = _require(venue_raw, "name", (str,), tool_name)
        capacity = _as_int(
            _require(venue_raw, "capacity", (int, float), tool_name), f"venues[{index}].capacity", tool_name
        )
        cost = _as_number(_require(venue_raw, "cost", (int, float), tool_name), f"venues[{index}].cost", tool_name)
        amenities_raw = _optional(venue_raw, "amenities", (list,), tool_name) or []
        amenities = [str(item) for item in amenities_raw]
        venues.append(VenueOption(name=name, capacity=capacity, cost=cost, amenities=amenities))

    required_capacity_raw = _optional(arguments, "required_capacity", (int, float), tool_name)
    required_capacity = (
        _as_int(required_capacity_raw, "required_capacity", tool_name) if required_capacity_raw is not None else None
    )

    result = compare_venue_options(venues, required_capacity)
    return _serialize(result)


def _handle_calculate_travel_cost(arguments: dict[str, Any]) -> dict[str, Any]:
    tool_name = "calculate_travel_cost"
    origin = _require(arguments, "origin", (str,), tool_name)
    destination = _require(arguments, "destination", (str,), tool_name)
    number_of_travelers = _as_int(
        _require(arguments, "number_of_travelers", (int, float), tool_name), "number_of_travelers", tool_name
    )
    cost_per_km_per_traveler = _as_number(
        _require(arguments, "cost_per_km_per_traveler", (int, float), tool_name),
        "cost_per_km_per_traveler",
        tool_name,
    )

    result = calculate_travel_cost(origin, destination, number_of_travelers, cost_per_km_per_traveler)
    return _serialize(result)


def _handle_check_weather(arguments: dict[str, Any]) -> dict[str, Any]:
    tool_name = "check_weather"
    location = _require(arguments, "location", (str,), tool_name)
    forecast_date_raw = _require(arguments, "forecast_date", (str,), tool_name)
    forecast_date = _parse_date(forecast_date_raw, "forecast_date", tool_name)

    result = check_weather(location, forecast_date)
    return _serialize(result)


TOOL_HANDLERS: dict[str, ToolHandler] = {
    "calculate_wedding_budget": _handle_calculate_wedding_budget,
    "calculate_catering_cost": _handle_calculate_catering_cost,
    "calculate_guest_capacity": _handle_calculate_guest_capacity,
    "create_wedding_schedule": _handle_create_wedding_schedule,
    "create_shopping_list": _handle_create_shopping_list,
    "compare_venue_options": _handle_compare_venue_options,
    "calculate_travel_cost": _handle_calculate_travel_cost,
    "check_weather": _handle_check_weather,
}

_SCHEMA_NAMES = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
if _SCHEMA_NAMES != set(TOOL_HANDLERS):
    raise RuntimeError("TOOL_SCHEMAS and TOOL_HANDLERS must define exactly the same tool names")


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Safely execute a named tool with LLM-provided arguments.

    Dispatch is a fixed-dictionary lookup only — an unknown name raises
    ToolInputError rather than attempting any dynamic resolution.
    """
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        raise ToolInputError(f"Unknown tool: '{name}'")
    return handler(arguments)
