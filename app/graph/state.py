"""Typed state for the Wedora Planning Graph (Stage 9), extended in Stage 10
with session memory integration (known_requirements)."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

BudgetStatus = Literal["not_applicable", "within_budget", "over_budget"]


class RequirementAnalysis(BaseModel):
    """Structured extraction of a user's wedding-planning request."""

    guest_count: int | None = Field(default=None, description="Number of guests, if mentioned.")
    total_budget: float | None = Field(default=None, description="Total budget amount, if mentioned.")
    location: str | None = Field(default=None, description="Wedding location or city, if mentioned.")
    style: str | None = Field(
        default=None, description="Wedding style or cultural tradition, e.g. 'traditional South Indian'."
    )
    duration_days: int | None = Field(default=None, description="Number of wedding days, if mentioned.")
    wedding_date: str | None = Field(default=None, description="Wedding date, if mentioned (in whatever form the user gave it).")
    food_preference: str | None = Field(
        default=None, description="Food/menu preference, e.g. 'vegetarian', 'no onion-garlic', if mentioned."
    )
    cost_per_guest_estimate: float | None = Field(
        default=None,
        description="A reasonable catering cost-per-guest estimate if the user didn't give one directly.",
    )
    meal_events: int | None = Field(
        default=None, description="Number of separate meal events to cater for, if mentioned or implied."
    )
    selected_option_updates: dict[str, str] | None = Field(
        default=None,
        description=(
            "Any option the user just confirmed/selected in THIS message, e.g. "
            "{'venue': 'Grand Kalyana Mandapam'}. Omit or leave empty if nothing was newly selected."
        ),
    )
    needs_rag: bool = Field(
        description="Whether answering requires looking up wedding traditions, ceremonies, or planning knowledge."
    )
    needs_tools: bool = Field(
        description=(
            "Whether answering requires a calculation: budget, catering cost, guest capacity, "
            "schedule, shopping list, venue comparison, travel cost, or weather."
        )
    )
    rag_query: str | None = Field(
        default=None, description="If needs_rag, the search query to use against the knowledge base."
    )


class WedoraGraphState(TypedDict, total=False):
    """The LangGraph state threaded through every node."""

    user_request: str
    known_requirements: dict  # session memory snapshot, seeded before the graph runs
    requirements: dict
    retrieved_knowledge: Annotated[list[str], operator.add]
    tool_call_log: Annotated[list[dict], operator.add]
    wedding_plan: str
    budget_status: BudgetStatus
    budget_details: dict
    optimization_count: int
    final_response: str
    node_log: Annotated[list[str], operator.add]


@dataclass(frozen=True)
class WedoraGraphResult:
    """A caller-friendly view of the final graph state."""

    final_response: str
    requirements: dict = field(default_factory=dict)
    budget_status: BudgetStatus = "not_applicable"
    budget_details: dict = field(default_factory=dict)
    optimization_count: int = 0
    tool_call_log: list[dict] = field(default_factory=list)
    retrieved_knowledge: list[str] = field(default_factory=list)
    node_log: list[str] = field(default_factory=list)
