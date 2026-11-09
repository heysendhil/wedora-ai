"""Turns a WedoraGraphResult's tool_call_log into UI-ready plan state.

Kept separate from main.py so the mapping from tool name to display section
is a plain, testable function rather than logic buried in the Streamlit script.
"""

from __future__ import annotations

import json
from typing import Any

# Maps a tool name to the short key the Streamlit UI uses for that result.
TOOL_RESULT_KEYS: dict[str, str] = {
    "calculate_wedding_budget": "budget",
    "calculate_catering_cost": "catering",
    "calculate_guest_capacity": "guest_capacity",
    "create_wedding_schedule": "schedule",
    "create_shopping_list": "shopping_list",
    "compare_venue_options": "venues",
    "calculate_travel_cost": "travel",
    "check_weather": "weather",
}


def extract_latest_tool_results(tool_call_log: list[dict[str, Any]]) -> dict[str, dict]:
    """Return the most recent successful result per tool, keyed by short name.

    Entries with an unrecognized tool name, invalid JSON, or an "error" key
    (a failed tool call) are skipped. Later entries in the log win over
    earlier ones for the same tool, so this reflects the latest state.
    """
    latest: dict[str, dict] = {}

    for entry in tool_call_log:
        key = TOOL_RESULT_KEYS.get(entry.get("tool_name"))
        if key is None:
            continue

        output = entry.get("output")
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError):
            continue

        if isinstance(parsed, dict) and "error" not in parsed:
            latest[key] = parsed

    return latest
