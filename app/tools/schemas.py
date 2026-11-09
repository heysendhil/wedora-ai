"""Tool-calling schemas for Wedora's wedding-planning tools.

Each entry follows the OpenAI-style `tools` parameter format:
{"type": "function", "function": {"name", "description", "parameters"}}.
This shape is reused as-is for Gemini too — app/llm/tool_calling.py reshapes
each entry's "parameters" JSON Schema into a Gemini FunctionDeclaration rather
than duplicating the schema content. Names here must exactly match the
handler names registered in app/tools/registry.py — a consistency check at
import time there enforces it.
"""

from __future__ import annotations

CALCULATE_WEDDING_BUDGET_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate_wedding_budget",
        "description": (
            "Split a total wedding budget across spending categories (e.g. venue, "
            "catering, decoration, photography, attire, transportation, invitations, "
            "accommodation, miscellaneous). Use this whenever the user gives a total "
            "budget and wants to know how to allocate it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "total_budget": {
                    "type": "number",
                    "description": "The total wedding budget amount.",
                },
                "category_percentages": {
                    "type": "object",
                    "description": (
                        "Optional mapping of category name to percentage of the total "
                        "budget (values must sum to 100). If omitted, an illustrative "
                        "default split is used."
                    ),
                    "additionalProperties": {"type": "number"},
                },
            },
            "required": ["total_budget"],
        },
    },
}

CALCULATE_CATERING_COST_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate_catering_cost",
        "description": (
            "Estimate total catering cost from guest count, cost per guest, and the "
            "number of meal events (e.g. wedding lunch and reception dinner count as 2)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "guest_count": {"type": "integer", "description": "Number of guests to cater for."},
                "cost_per_guest": {"type": "number", "description": "Catering cost per guest, per meal event."},
                "number_of_meal_events": {
                    "type": "integer",
                    "description": "How many separate meal events need catering.",
                },
            },
            "required": ["guest_count", "cost_per_guest", "number_of_meal_events"],
        },
    },
}

CALCULATE_GUEST_CAPACITY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate_guest_capacity",
        "description": (
            "Check whether a guest count fits a venue's capacity in a single seating, "
            "and if not, how many serving sittings would be required."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "guest_count": {"type": "integer", "description": "Number of guests to seat."},
                "venue_capacity": {"type": "integer", "description": "Maximum seated capacity of the venue."},
            },
            "required": ["guest_count", "venue_capacity"],
        },
    },
}

CREATE_WEDDING_SCHEDULE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_wedding_schedule",
        "description": (
            "Build a day-by-day wedding schedule from a list of events, each with a "
            "duration and an optional preferred start time. Events for the same day "
            "should be listed in the chronological order they should happen."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "wedding_duration_days": {
                    "type": "integer",
                    "description": "Total number of days the wedding spans.",
                },
                "events": {
                    "type": "array",
                    "description": "The events to schedule.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Event name, e.g. 'Muhurtham'."},
                            "day": {
                                "type": "integer",
                                "description": "Which day of the wedding this event falls on (1-indexed).",
                            },
                            "duration_minutes": {"type": "integer", "description": "How long the event lasts."},
                            "preferred_start_time": {
                                "type": "string",
                                "description": "Optional preferred start time as 'HH:MM' (24-hour).",
                            },
                        },
                        "required": ["name", "day", "duration_minutes"],
                    },
                },
                "default_start_time": {
                    "type": "string",
                    "description": "Optional default day start time as 'HH:MM' (24-hour), used for events without a preferred_start_time.",
                },
            },
            "required": ["wedding_duration_days", "events"],
        },
    },
}

CREATE_SHOPPING_LIST_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_shopping_list",
        "description": (
            "Build a structured shopping list from (event, item, quantity) entries, "
            "grouped by event and totalled by item across events."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "The shopping list entries.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "event": {"type": "string", "description": "Which event this item is for."},
                            "item": {"type": "string", "description": "The item name."},
                            "quantity": {"type": "integer", "description": "How many of this item are needed."},
                        },
                        "required": ["event", "item", "quantity"],
                    },
                },
            },
            "required": ["items"],
        },
    },
}

COMPARE_VENUE_OPTIONS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "compare_venue_options",
        "description": (
            "Compare structured venue options by cost and capacity, ranking them and "
            "flagging which meet a required guest capacity."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "venues": {
                    "type": "array",
                    "description": "The venues to compare.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Venue name."},
                            "capacity": {"type": "integer", "description": "Maximum seated capacity."},
                            "cost": {"type": "number", "description": "Total rental cost."},
                            "amenities": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional list of amenities.",
                            },
                        },
                        "required": ["name", "capacity", "cost"],
                    },
                },
                "required_capacity": {
                    "type": "integer",
                    "description": "Optional minimum guest capacity the venue must meet.",
                },
            },
            "required": ["venues"],
        },
    },
}

CALCULATE_TRAVEL_COST_SCHEMA = {
    "type": "function",
    "function": {
        "name": "calculate_travel_cost",
        "description": (
            "Estimate total travel cost for a group between two locations, based on "
            "distance, cost per km per traveler, and number of travelers. Uses demo "
            "distance data since no real routing API is configured."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "Starting location."},
                "destination": {"type": "string", "description": "Destination location."},
                "number_of_travelers": {"type": "integer", "description": "How many people are traveling."},
                "cost_per_km_per_traveler": {
                    "type": "number",
                    "description": "Travel cost per kilometer, per traveler.",
                },
            },
            "required": ["origin", "destination", "number_of_travelers", "cost_per_km_per_traveler"],
        },
    },
}

CHECK_WEATHER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "check_weather",
        "description": (
            "Look up a weather forecast for a wedding location and date. Uses demo "
            "weather data since no real weather API is configured."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "Location to check the forecast for."},
                "forecast_date": {
                    "type": "string",
                    "description": "Date to check, as an ISO date string 'YYYY-MM-DD'.",
                },
            },
            "required": ["location", "forecast_date"],
        },
    },
}

TOOL_SCHEMAS: list[dict] = [
    CALCULATE_WEDDING_BUDGET_SCHEMA,
    CALCULATE_CATERING_COST_SCHEMA,
    CALCULATE_GUEST_CAPACITY_SCHEMA,
    CREATE_WEDDING_SCHEDULE_SCHEMA,
    CREATE_SHOPPING_LIST_SCHEMA,
    COMPARE_VENUE_OPTIONS_SCHEMA,
    CALCULATE_TRAVEL_COST_SCHEMA,
    CHECK_WEATHER_SCHEMA,
]
