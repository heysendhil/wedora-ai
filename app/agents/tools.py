"""LangChain tool adapters for the Wedora Planning Agent.

These wrap two existing, framework-agnostic pieces rather than reimplementing
anything:
- app/rag/retriever.py's Retriever, exposed as a single knowledge-base search tool.
- app/tools/registry.py's execute_tool(), which already validates arguments and
  safely dispatches (by fixed name lookup) to the 8 wedding-planning tools.

Pydantic args_schema models give LangChain (and the LLM) a structured, typed
view of each tool's parameters; execute_tool() still performs the business-rule
validation (e.g. percentages summing to 100, positive guest counts) it always
has, so nothing about the underlying tools changes for this stage.
"""

from __future__ import annotations

import json
import logging
from typing import Callable

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from app.rag.retriever import DEFAULT_TOP_K, Retriever
from app.tools.errors import ToolExecutionError, ToolInputError
from app.tools.registry import execute_tool

logger = logging.getLogger(__name__)


def _call_tool_safely(tool_name: str, arguments: dict) -> str:
    """Execute a registered tool and return a JSON string result, never raising."""
    logger.info("Agent calling tool '%s' with arguments: %s", tool_name, arguments)
    try:
        result = execute_tool(tool_name, arguments)
    except (ToolInputError, ToolExecutionError) as exc:
        logger.warning("Tool '%s' failed: %s", tool_name, exc)
        return json.dumps({"error": str(exc)})
    logger.info("Tool '%s' executed successfully", tool_name)
    return json.dumps(result)


# ---- knowledge-base search (RAG) tool ---------------------------------------------


class SearchKnowledgeBaseArgs(BaseModel):
    query: str = Field(description="What to search for in Wedora's wedding-planning knowledge base.")


def _build_knowledge_base_tool(retriever: Retriever, top_k: int) -> BaseTool:
    def search_wedding_knowledge_base(query: str) -> str:
        logger.info("Agent searching knowledge base for: %r", query)
        chunks = retriever.retrieve(query, top_k=top_k)

        if not chunks:
            return "No relevant information found in the knowledge base."

        blocks = [
            f"[{index}] {chunk.title} ({chunk.source_path}, category: {chunk.category}):\n{chunk.content}"
            for index, chunk in enumerate(chunks, start=1)
        ]
        return "\n\n".join(blocks)

    return StructuredTool.from_function(
        func=search_wedding_knowledge_base,
        name="search_wedding_knowledge_base",
        description=(
            "Search Wedora's wedding-planning knowledge base for information about "
            "wedding traditions, ceremonies, customs, venue types, catering styles, "
            "decoration themes, photography guidance, guest management, schedules, "
            "and checklists. Use this for 'what/how/why' questions about wedding "
            "planning knowledge, not for calculations."
        ),
        args_schema=SearchKnowledgeBaseArgs,
    )


# ---- wedding-planning tool argument schemas ---------------------------------------


class CalculateWeddingBudgetArgs(BaseModel):
    total_budget: float = Field(description="The total wedding budget amount.")
    category_percentages: dict[str, float] | None = Field(
        default=None,
        description=(
            "Optional mapping of category name to percentage of the total budget "
            "(values must sum to 100). If omitted, an illustrative default split is used."
        ),
    )


class CalculateCateringCostArgs(BaseModel):
    guest_count: int = Field(description="Number of guests to cater for.")
    cost_per_guest: float = Field(description="Catering cost per guest, per meal event.")
    number_of_meal_events: int = Field(description="How many separate meal events need catering.")


class CalculateGuestCapacityArgs(BaseModel):
    guest_count: int = Field(description="Number of guests to seat.")
    venue_capacity: int = Field(description="Maximum seated capacity of the venue.")


class ScheduleEventArg(BaseModel):
    name: str = Field(description="Event name, e.g. 'Muhurtham'.")
    day: int = Field(description="Which day of the wedding this event falls on (1-indexed).")
    duration_minutes: int = Field(description="How long the event lasts, in minutes.")
    preferred_start_time: str | None = Field(
        default=None, description="Optional preferred start time as 'HH:MM' (24-hour)."
    )


class CreateWeddingScheduleArgs(BaseModel):
    wedding_duration_days: int = Field(description="Total number of days the wedding spans.")
    events: list[ScheduleEventArg] = Field(
        description="The events to schedule. List each day's events in chronological order."
    )
    default_start_time: str | None = Field(
        default=None,
        description="Optional default day start time as 'HH:MM', used for events without a preferred_start_time.",
    )


class ShoppingListItemArg(BaseModel):
    event: str = Field(description="Which event this item is for.")
    item: str = Field(description="The item name.")
    quantity: int = Field(description="How many of this item are needed.")


class CreateShoppingListArgs(BaseModel):
    items: list[ShoppingListItemArg] = Field(description="The shopping list entries.")


class VenueOptionArg(BaseModel):
    name: str = Field(description="Venue name.")
    capacity: int = Field(description="Maximum seated capacity.")
    cost: float = Field(description="Total rental cost.")
    amenities: list[str] | None = Field(default=None, description="Optional list of amenities.")


class CompareVenueOptionsArgs(BaseModel):
    venues: list[VenueOptionArg] = Field(description="The venues to compare.")
    required_capacity: int | None = Field(
        default=None, description="Optional minimum guest capacity the venue must meet."
    )


class CalculateTravelCostArgs(BaseModel):
    origin: str = Field(description="Starting location.")
    destination: str = Field(description="Destination location.")
    number_of_travelers: int = Field(description="How many people are traveling.")
    cost_per_km_per_traveler: float = Field(description="Travel cost per kilometer, per traveler.")


class CheckWeatherArgs(BaseModel):
    location: str = Field(description="Location to check the forecast for.")
    forecast_date: str = Field(description="Date to check, as an ISO date string 'YYYY-MM-DD'.")


# ---- wedding-planning tool wrappers ------------------------------------------------


def _calculate_wedding_budget(
    total_budget: float, category_percentages: dict[str, float] | None = None
) -> str:
    arguments: dict = {"total_budget": total_budget}
    if category_percentages is not None:
        arguments["category_percentages"] = category_percentages
    return _call_tool_safely("calculate_wedding_budget", arguments)


def _calculate_catering_cost(guest_count: int, cost_per_guest: float, number_of_meal_events: int) -> str:
    return _call_tool_safely(
        "calculate_catering_cost",
        {"guest_count": guest_count, "cost_per_guest": cost_per_guest, "number_of_meal_events": number_of_meal_events},
    )


def _calculate_guest_capacity(guest_count: int, venue_capacity: int) -> str:
    return _call_tool_safely(
        "calculate_guest_capacity", {"guest_count": guest_count, "venue_capacity": venue_capacity}
    )


def _create_wedding_schedule(
    wedding_duration_days: int,
    events: list[ScheduleEventArg],
    default_start_time: str | None = None,
) -> str:
    arguments: dict = {
        "wedding_duration_days": wedding_duration_days,
        "events": [event.model_dump(exclude_none=True) for event in events],
    }
    if default_start_time:
        arguments["default_start_time"] = default_start_time
    return _call_tool_safely("create_wedding_schedule", arguments)


def _create_shopping_list(items: list[ShoppingListItemArg]) -> str:
    return _call_tool_safely("create_shopping_list", {"items": [item.model_dump() for item in items]})


def _compare_venue_options(venues: list[VenueOptionArg], required_capacity: int | None = None) -> str:
    arguments: dict = {"venues": [venue.model_dump(exclude_none=True) for venue in venues]}
    if required_capacity is not None:
        arguments["required_capacity"] = required_capacity
    return _call_tool_safely("compare_venue_options", arguments)


def _calculate_travel_cost(
    origin: str, destination: str, number_of_travelers: int, cost_per_km_per_traveler: float
) -> str:
    return _call_tool_safely(
        "calculate_travel_cost",
        {
            "origin": origin,
            "destination": destination,
            "number_of_travelers": number_of_travelers,
            "cost_per_km_per_traveler": cost_per_km_per_traveler,
        },
    )


def _check_weather(location: str, forecast_date: str) -> str:
    return _call_tool_safely("check_weather", {"location": location, "forecast_date": forecast_date})


_WEDDING_PLANNING_TOOL_SPECS: list[tuple[str, str, Callable, type[BaseModel]]] = [
    (
        "calculate_wedding_budget",
        "Split a total wedding budget across spending categories (venue, catering, "
        "decoration, photography, attire, transportation, invitations, accommodation, "
        "miscellaneous, or custom categories). Use for budget allocation questions.",
        _calculate_wedding_budget,
        CalculateWeddingBudgetArgs,
    ),
    (
        "calculate_catering_cost",
        "Estimate total catering cost from guest count, cost per guest, and number of meal events.",
        _calculate_catering_cost,
        CalculateCateringCostArgs,
    ),
    (
        "calculate_guest_capacity",
        "Check whether a guest count fits a venue's capacity in a single seating, and "
        "how many sittings would be required if not.",
        _calculate_guest_capacity,
        CalculateGuestCapacityArgs,
    ),
    (
        "create_wedding_schedule",
        "Build a day-by-day wedding schedule from a list of events with durations and "
        "optional preferred start times.",
        _create_wedding_schedule,
        CreateWeddingScheduleArgs,
    ),
    (
        "create_shopping_list",
        "Build a structured shopping list from (event, item, quantity) entries, grouped "
        "by event and totalled by item.",
        _create_shopping_list,
        CreateShoppingListArgs,
    ),
    (
        "compare_venue_options",
        "Compare structured venue options by cost and capacity, ranking them and "
        "flagging which meet a required guest capacity.",
        _compare_venue_options,
        CompareVenueOptionsArgs,
    ),
    (
        "calculate_travel_cost",
        "Estimate total travel cost for a group between two locations. Uses demo "
        "distance data since no real routing API is configured.",
        _calculate_travel_cost,
        CalculateTravelCostArgs,
    ),
    (
        "check_weather",
        "Look up a weather forecast for a wedding location and date. Uses demo weather "
        "data since no real weather API is configured.",
        _check_weather,
        CheckWeatherArgs,
    ),
]


def build_wedding_planning_tools() -> list[BaseTool]:
    """Build just the 8 calculation/structuring tools (no knowledge-base search).

    Used by the Stage 9 graph's tool_execution node, which has its own dedicated
    node for RAG and only needs the LLM choosing among the calculation tools.
    """
    return [
        StructuredTool.from_function(func=func, name=name, description=description, args_schema=args_schema)
        for name, description, func, args_schema in _WEDDING_PLANNING_TOOL_SPECS
    ]


def build_agent_tools(retriever: Retriever, top_k: int = DEFAULT_TOP_K) -> list[BaseTool]:
    """Build the full set of LangChain tools available to the Wedora Planning Agent:
    the knowledge-base search tool plus all 8 wedding-planning tools."""
    return [_build_knowledge_base_tool(retriever, top_k), *build_wedding_planning_tools()]
