"""Node implementations for the Wedora Planning Graph (Stage 9).

Each method is a LangGraph node: it takes the current WedoraGraphState and
returns a partial-state dict to merge in. RAG and tool execution reuse the
same underlying pieces as Stages 4-8 (Retriever, the tool registry via
build_wedding_planning_tools) rather than reimplementing anything.
"""

from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI

from app.agents.tools import build_wedding_planning_tools
from app.config.settings import Settings
from app.graph.state import RequirementAnalysis, WedoraGraphState
from app.rag.retriever import DEFAULT_TOP_K, Retriever

logger = logging.getLogger(__name__)

DEFAULT_MAX_OPTIMIZATION_ITERATIONS = 3
COST_REDUCTION_FACTOR = 0.85  # each optimization pass reduces cost-per-guest by 15%

REQUIREMENT_ANALYSIS_PROMPT = (
    "Extract structured wedding-planning requirements from ONLY the user's latest "
    "message below — do not guess at fields it doesn't mention; leave those as null. "
    "Earlier requirements (budget, guest count, etc.) are remembered separately across "
    "the conversation, so you only need to report what is new or changed in this message. "
    "Set needs_rag to true if answering requires wedding traditions, ceremonies, "
    "customs, venue types, catering styles, decoration, photography guidance, "
    "guest management, schedules, or checklist knowledge. Set needs_tools to true "
    "if answering requires a calculation: budget allocation, catering cost, guest "
    "capacity, schedule creation, shopping list, venue comparison, travel cost, or "
    "weather. Both may be true, and both may be false (e.g. a general greeting). "
    "If this message gives a cost-per-guest estimate or confirms/selects an option "
    "(e.g. a venue), report it; otherwise leave those null too."
)

TOOL_EXECUTION_PROMPT = (
    "Given these wedding requirements, call whichever calculation tools support "
    "full wedding planning: calculate_wedding_budget, calculate_catering_cost, "
    "create_wedding_schedule, create_shopping_list, and compare_venue_options. "
    "If a tool needs an input the user didn't give exactly (e.g. cost-per-guest, "
    "a day-by-day event list, shopping-list items, or venues to compare), use a "
    "reasonable, typical estimate or example for a wedding of this size and style "
    "instead of skipping the tool — every invented number or item will be clearly "
    "labeled as an estimate/example downstream, so a sensible assumption is better "
    "than an empty section. Never use a real business or vendor name in an "
    "invented example; use a generic type instead (e.g. 'Grand Kalyana Mandapam', "
    "'City Convention Hall'). Only skip a tool that is genuinely irrelevant to the "
    "request — e.g. don't calculate travel cost or check the weather unless the "
    "user asked about travel or the weather."
)

PLAN_GENERATION_PROMPT = (
    "You are the Wedora Planning Agent. Using the requirements, any retrieved "
    "knowledge-base information, and any tool results provided below, write a "
    "clear, well-organized response. Combine the information rather than just "
    "listing it.\n\n"
    "STRUCTURE: If the user is asking for a full/complete wedding plan, use "
    "these sections, in order, with these exact headings:\n"
    "1. Wedding Overview\n"
    "2. Planning Strategy\n"
    "3. Budget Breakdown\n"
    "4. Venue Requirements\n"
    "5. Catering Plan\n"
    "6. Ceremony/Event Schedule\n"
    "7. Photography & Decoration\n"
    "8. Guest Management\n"
    "9. Shopping List\n"
    "10. Risks and Considerations\n"
    "11. Next Steps\n"
    "Omit a section (don't fabricate content for it) if you have nothing "
    "grounded to put there. If the user instead asked a narrow, single-topic "
    "question (e.g. only catering cost, only a schedule, only which ceremonies "
    "to include), answer that directly and concisely — do not force the full "
    "11-section structure onto a focused question.\n\n"
    "PROVENANCE: Always make it clear which of three sources a piece of "
    "information came from:\n"
    "- Knowledge-base facts: cite the source inline by title in brackets, e.g. "
    "'[Tamil Wedding Day Rituals]'. Never state a knowledge-base-derived fact "
    "without its citation.\n"
    "- Tool-calculated values: label them '(calculated)', e.g. 'Estimated "
    "catering cost: ₹1,50,000 (calculated)'.\n"
    "- Your own suggestions not backed by retrieved knowledge or a tool "
    "result: label them '(Wedora recommendation)'.\n\n"
    "PRICING: Any figure that came from demo/mock data (tool results whose "
    "data_source field starts with 'mock_demo') or from an assumption you "
    "made yourself (e.g. an estimated cost-per-guest the user never gave) "
    "must be labeled '(estimated — not a real quote)'. Never present "
    "illustrative or demo pricing as real, current market rates. Do not "
    "fabricate numbers not present in the tool results or requirements.\n\n"
    "VENDORS: Never invent factual vendor, venue, or business names. Refer to "
    "venue/vendor types generically (e.g. 'a kalyana mandapam', 'a local "
    "caterer') unless the user themselves named a specific option."
)


def _format_requirements(requirements: dict) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in requirements.items() if value is not None)


# Fields carried over from session memory unless this turn's message overrides them.
_CARRIED_FIELDS = (
    "guest_count",
    "total_budget",
    "location",
    "style",
    "duration_days",
    "wedding_date",
    "food_preference",
    "cost_per_guest_estimate",
    "meal_events",
)


def _merge_requirements(known_requirements: dict, new_analysis: RequirementAnalysis) -> dict:
    """Merge this turn's freshly extracted fields on top of remembered ones.

    A field is only overwritten when the new message actually mentions it
    (non-None); otherwise the remembered value carries forward. needs_rag,
    needs_tools, and rag_query are always taken fresh — they describe this
    turn's message, not a durable fact. selected_options accumulates.
    """
    extracted = new_analysis.model_dump()
    selected_updates = extracted.pop("selected_option_updates", None) or {}

    merged = dict(known_requirements)
    for key in _CARRIED_FIELDS:
        value = extracted.get(key)
        if value is not None:
            merged[key] = value

    selected_options = dict(known_requirements.get("selected_options") or {})
    selected_options.update(selected_updates)
    merged["selected_options"] = selected_options

    merged["needs_rag"] = extracted["needs_rag"]
    merged["needs_tools"] = extracted["needs_tools"]
    merged["rag_query"] = extracted["rag_query"]

    return merged


class WedoraGraphNodes:
    """Holds the LLM/tool/retriever instances the graph's nodes need, and
    exposes each node plus routing decision as a bound method."""

    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        max_optimization_iterations: int = DEFAULT_MAX_OPTIMIZATION_ITERATIONS,
        rag_top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._retriever = retriever
        self._max_optimization_iterations = max_optimization_iterations
        self._rag_top_k = rag_top_k

        self._llm = ChatGoogleGenerativeAI(model=settings.google_model, google_api_key=settings.google_api_key)
        self._requirement_extractor = self._llm.with_structured_output(RequirementAnalysis)

        wedding_tools: list[BaseTool] = build_wedding_planning_tools()
        self._tools_by_name: dict[str, BaseTool] = {tool.name: tool for tool in wedding_tools}
        self._tool_selector = self._llm.bind_tools(wedding_tools)

    # ---- nodes ---------------------------------------------------------------

    def analyze_requirements(self, state: WedoraGraphState) -> dict:
        logger.info("Entering node 'analyze_requirements'")
        analysis: RequirementAnalysis = self._requirement_extractor.invoke(
            [SystemMessage(content=REQUIREMENT_ANALYSIS_PROMPT), HumanMessage(content=state["user_request"])]
        )

        known_requirements = state.get("known_requirements") or {}
        merged = _merge_requirements(known_requirements, analysis)

        logger.info(
            "Requirements: guests=%s budget=%s needs_rag=%s needs_tools=%s (carried from memory: %s)",
            merged.get("guest_count"),
            merged.get("total_budget"),
            merged["needs_rag"],
            merged["needs_tools"],
            sorted(known_requirements.keys()),
        )
        return {
            "requirements": merged,
            "optimization_count": 0,
            "node_log": ["analyze_requirements"],
        }

    def rag_research(self, state: WedoraGraphState) -> dict:
        logger.info("Entering node 'rag_research'")
        requirements = state["requirements"]
        query = requirements.get("rag_query") or state["user_request"]

        chunks = self._retriever.retrieve(query, top_k=self._rag_top_k)
        logger.info("RAG retrieved %d chunk(s) for query: %r", len(chunks), query)

        formatted = [f"[{index}] {chunk.title} ({chunk.source_path}): {chunk.content}" for index, chunk in enumerate(chunks, start=1)]
        return {"retrieved_knowledge": formatted, "node_log": ["rag_research"]}

    def tool_execution(self, state: WedoraGraphState) -> dict:
        iteration = state.get("optimization_count", 0)
        logger.info("Entering node 'tool_execution' (iteration=%d)", iteration)

        requirements = state["requirements"]
        context = _format_requirements(requirements)

        ai_message = self._tool_selector.invoke(
            [SystemMessage(content=TOOL_EXECUTION_PROMPT), HumanMessage(content=context)]
        )
        tool_calls = ai_message.tool_calls or []
        logger.info("Tool execution selected %d tool call(s): %s", len(tool_calls), [tc["name"] for tc in tool_calls])

        executed: list[dict] = []
        for tool_call in tool_calls:
            name = tool_call["name"]
            arguments = tool_call["args"]
            tool = self._tools_by_name.get(name)

            if tool is None:
                logger.warning("tool_execution: unknown tool requested: '%s'", name)
                output = json.dumps({"error": f"Unknown tool: {name}"})
            else:
                try:
                    output = tool.invoke(arguments)
                except Exception as exc:  # e.g. pydantic ValidationError on bad args
                    logger.warning("Tool '%s' failed: %s", name, exc)
                    output = json.dumps({"error": str(exc)})
                else:
                    logger.info("Tool '%s' executed successfully", name)

            executed.append({"tool_name": name, "arguments": arguments, "output": output})

        return {"tool_call_log": executed, "node_log": ["tool_execution"]}

    def generate_wedding_plan(self, state: WedoraGraphState) -> dict:
        logger.info("Entering node 'generate_wedding_plan'")
        context = self._build_plan_context(state)
        ai_message = self._llm.invoke([SystemMessage(content=PLAN_GENERATION_PROMPT), HumanMessage(content=context)])
        return {"wedding_plan": ai_message.text or "", "node_log": ["generate_wedding_plan"]}

    def validate_budget(self, state: WedoraGraphState) -> dict:
        logger.info("Entering node 'validate_budget'")
        requirements = state["requirements"]
        total_budget = requirements.get("total_budget")

        catering_result = self._latest_successful_tool_result(state, "calculate_catering_cost")
        budget_result = self._latest_successful_tool_result(state, "calculate_wedding_budget")

        if total_budget is None or catering_result is None or budget_result is None:
            logger.info("Budget validation: not applicable (missing budget or tool results)")
            return {"budget_status": "not_applicable", "node_log": ["validate_budget"]}

        catering_cost = catering_result.get("total_cost")
        catering_allocation = next(
            (allocation["amount"] for allocation in budget_result.get("allocations", []) if allocation["category"] == "catering"),
            None,
        )

        if catering_cost is None or catering_allocation is None:
            logger.info("Budget validation: not applicable (catering figures unavailable)")
            return {"budget_status": "not_applicable", "node_log": ["validate_budget"]}

        over_budget = catering_cost > catering_allocation
        status: str = "over_budget" if over_budget else "within_budget"
        logger.info(
            "Budget validation: catering_cost=%.2f catering_allocation=%.2f -> %s",
            catering_cost,
            catering_allocation,
            status,
        )
        return {
            "budget_status": status,
            "budget_details": {
                "catering_cost": catering_cost,
                "catering_allocation": catering_allocation,
                "difference": round(catering_cost - catering_allocation, 2),
            },
            "node_log": ["validate_budget"],
        }

    def optimize_plan(self, state: WedoraGraphState) -> dict:
        iteration = state.get("optimization_count", 0) + 1
        logger.info("Entering node 'optimize_plan' (optimization iteration %d)", iteration)

        requirements = dict(state["requirements"])
        current_cost_per_guest = requirements.get("cost_per_guest_estimate") or 500.0
        reduced_cost_per_guest = round(current_cost_per_guest * COST_REDUCTION_FACTOR, 2)
        requirements["cost_per_guest_estimate"] = reduced_cost_per_guest

        logger.info(
            "Optimization: reducing cost_per_guest_estimate from %.2f to %.2f",
            current_cost_per_guest,
            reduced_cost_per_guest,
        )

        return {
            "requirements": requirements,
            "optimization_count": iteration,
            "node_log": ["optimize_plan"],
        }

    def final_response(self, state: WedoraGraphState) -> dict:
        logger.info("Entering node 'final_response'")
        budget_status = state.get("budget_status", "not_applicable")
        optimization_count = state.get("optimization_count", 0)
        plan = state.get("wedding_plan", "")

        notes: list[str] = []
        if budget_status == "within_budget" and optimization_count > 0:
            notes.append(f"Note: this plan was optimized {optimization_count} time(s) to fit the catering budget.")
        elif budget_status == "over_budget":
            notes.append(
                f"Note: after {optimization_count} optimization attempt(s), catering cost still exceeds the "
                "budgeted allocation. Consider increasing the budget or reducing the guest count."
            )

        final_text = plan if not notes else f"{plan}\n\n" + "\n".join(notes)

        logger.info("Final outcome: budget_status=%s optimization_count=%d", budget_status, optimization_count)
        return {"final_response": final_text, "node_log": ["final_response"]}

    # ---- conditional routing ---------------------------------------------------

    def route_after_requirements(self, state: WedoraGraphState) -> str:
        requirements = state["requirements"]
        if requirements.get("needs_rag"):
            return "rag_research"
        if requirements.get("needs_tools"):
            return "tool_execution"
        return "generate_wedding_plan"

    def route_after_rag(self, state: WedoraGraphState) -> str:
        if state["requirements"].get("needs_tools"):
            return "tool_execution"
        return "generate_wedding_plan"

    def route_after_budget_validation(self, state: WedoraGraphState) -> str:
        over_budget = state.get("budget_status") == "over_budget"
        under_iteration_limit = state.get("optimization_count", 0) < self._max_optimization_iterations
        if over_budget and under_iteration_limit:
            return "optimize_plan"
        return "final_response"

    # ---- helpers -----------------------------------------------------------

    @staticmethod
    def _latest_successful_tool_result(state: WedoraGraphState, tool_name: str) -> dict | None:
        for entry in reversed(state.get("tool_call_log", [])):
            if entry["tool_name"] != tool_name:
                continue
            try:
                parsed = json.loads(entry["output"])
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(parsed, dict) and "error" not in parsed:
                return parsed
        return None

    @staticmethod
    def _build_plan_context(state: WedoraGraphState) -> str:
        sections = [f"User request: {state['user_request']}", f"Requirements:\n{_format_requirements(state['requirements'])}"]

        retrieved_knowledge = state.get("retrieved_knowledge")
        if retrieved_knowledge:
            sections.append(
                "Knowledge base findings (cite each by its title in brackets when you use it, "
                "e.g. '[Tamil Wedding Day Rituals]'):\n" + "\n\n".join(retrieved_knowledge)
            )

        tool_call_log = state.get("tool_call_log")
        if tool_call_log:
            tool_summary = "\n".join(f"- {entry['tool_name']}: {entry['output']}" for entry in tool_call_log)
            sections.append(
                "Tool results (label figures from these '(calculated)'; any result whose "
                "data_source field starts with 'mock_demo' used demo/placeholder data, not "
                "real market data — label those '(estimated — not a real quote)' instead):\n"
                + tool_summary
            )

        return "\n\n".join(sections)
