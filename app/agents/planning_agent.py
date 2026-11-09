"""The Wedora Planning Agent (Stage 8): a LangChain-based agent that decides
whether the wedding-planning knowledge base (RAG) and/or the wedding-planning
tools are needed to answer a question, and combines what it retrieves and
computes into a final answer.

This uses LangChain's chat-model tool-calling directly (ChatGoogleGenerativeAI
.bind_tools, langchain_core message/tool types) with a small hand-written
loop, rather than langchain.agents' higher-level agent executor — in the
installed LangChain version that executor is implemented on top of LangGraph,
which this stage intentionally does not use yet (see the project README for
the stage plan).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI

from app.agents.tools import build_agent_tools
from app.config.settings import Settings
from app.rag.retriever import Retriever

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOOL_CALL_ROUNDS = 5

SYSTEM_PROMPT = (
    "You are the Wedora Planning Agent, an intelligent wedding planning assistant. "
    "You have two kinds of capabilities:\n"
    "1. search_wedding_knowledge_base — for questions about wedding traditions, "
    "ceremonies, customs, venue types, catering styles, decoration, photography, "
    "guest management, schedules, and checklists.\n"
    "2. Calculation/structuring tools — calculate_wedding_budget, "
    "calculate_catering_cost, calculate_guest_capacity, create_wedding_schedule, "
    "create_shopping_list, compare_venue_options, calculate_travel_cost, and "
    "check_weather.\n\n"
    "For each request, decide which of these are actually needed: some questions "
    "need only the knowledge base, some need only a calculation tool, some need "
    "both (e.g. a full wedding plan may need ceremony information from the "
    "knowledge base AND a budget or schedule from the tools), and some need "
    "neither. Call as many tools as necessary — including the knowledge-base "
    "search more than once for different sub-topics — before writing your final "
    "answer. Combine everything you retrieved and computed into one clear, "
    "well-organized final answer; do not just restate raw tool output verbatim.\n\n"
    "STRUCTURE: If the request is for a full/complete wedding plan, use these "
    "sections, in order, with these exact headings: 1. Wedding Overview, "
    "2. Planning Strategy, 3. Budget Breakdown, 4. Venue Requirements, "
    "5. Catering Plan, 6. Ceremony/Event Schedule, 7. Photography & Decoration, "
    "8. Guest Management, 9. Shopping List, 10. Risks and Considerations, "
    "11. Next Steps — omitting any section you have nothing grounded to put in, "
    "rather than fabricating content for it. For a narrow, single-topic question, "
    "answer directly and concisely instead of forcing this structure.\n\n"
    "PROVENANCE: Distinguish knowledge-base facts (cite the source title in "
    "brackets, e.g. '[Tamil Wedding Day Rituals]'), tool-calculated values "
    "(label '(calculated)'), and your own suggestions (label '(Wedora "
    "recommendation)').\n\n"
    "PRICING: Label any figure from demo/mock tool data (a data_source field "
    "starting with 'mock_demo') or from your own assumption (e.g. an estimated "
    "cost-per-guest the user never gave) as '(estimated — not a real quote)'. "
    "Never present illustrative or demo pricing as real, current market rates, "
    "and never fabricate a number not present in the tool results or "
    "requirements.\n\n"
    "VENDORS: Never invent factual vendor, venue, or business names — refer to "
    "venue/vendor types generically unless the user themselves named a specific "
    "option."
)


class AgentServiceError(Exception):
    """Raised when the planning agent fails unrecoverably."""


@dataclass(frozen=True)
class AgentToolCall:
    """A record of one tool the agent called and what it returned."""

    tool_name: str
    arguments: dict
    output: str


@dataclass(frozen=True)
class AgentResult:
    answer: str
    tool_calls: list[AgentToolCall] = field(default_factory=list)


class WedoraPlanningAgent:
    """Runs the agent loop: decide -> (search knowledge base and/or call tools) -> answer."""

    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        max_tool_call_rounds: int = DEFAULT_MAX_TOOL_CALL_ROUNDS,
    ) -> None:
        tools: list[BaseTool] = build_agent_tools(retriever)
        self._tools_by_name: dict[str, BaseTool] = {tool.name: tool for tool in tools}
        self._llm = ChatGoogleGenerativeAI(
            model=settings.google_model, google_api_key=settings.google_api_key
        ).bind_tools(tools)
        self._max_tool_call_rounds = max_tool_call_rounds

    def plan(self, user_message: str) -> AgentResult:
        """Answer a wedding-planning question, using RAG and/or tools as needed."""
        messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_message)]
        executed_tool_calls: list[AgentToolCall] = []

        for round_index in range(self._max_tool_call_rounds):
            ai_message = self._invoke_llm(messages)
            messages.append(ai_message)

            tool_calls = ai_message.tool_calls or []
            if not tool_calls:
                logger.info("Agent produced a final answer after %d tool-call round(s)", round_index)
                return AgentResult(answer=ai_message.text or "", tool_calls=executed_tool_calls)

            logger.info(
                "Agent selected %d tool call(s) in round %d: %s",
                len(tool_calls),
                round_index,
                [tool_call["name"] for tool_call in tool_calls],
            )

            for tool_call in tool_calls:
                log_entry = self._execute_tool_call(tool_call)
                executed_tool_calls.append(log_entry)
                messages.append(ToolMessage(content=log_entry.output, tool_call_id=tool_call["id"]))

        logger.warning("Reached max tool-call rounds (%d) without a final answer", self._max_tool_call_rounds)
        raise AgentServiceError(
            f"Exceeded maximum tool-call rounds ({self._max_tool_call_rounds}) without a final answer"
        )

    def _invoke_llm(self, messages: list[BaseMessage]) -> AIMessage:
        try:
            return self._llm.invoke(messages)
        except Exception as exc:  # LangChain surfaces provider failures as plain exceptions here
            logger.error("LangChain LLM call failed: %s", exc)
            raise AgentServiceError(f"LLM request failed: {exc}") from exc

    def _execute_tool_call(self, tool_call: dict) -> AgentToolCall:
        name = tool_call["name"]
        arguments = tool_call["args"]
        tool = self._tools_by_name.get(name)

        if tool is None:
            logger.warning("Agent requested unknown tool '%s'", name)
            return AgentToolCall(tool_name=name, arguments=arguments, output=f'{{"error": "Unknown tool: {name}"}}')

        try:
            output = tool.invoke(arguments)
        except Exception as exc:  # e.g. pydantic ValidationError on bad tool-call args
            logger.warning("Tool '%s' failed argument validation: %s", name, exc)
            output = f'{{"error": "Invalid arguments for tool \'{name}\': {exc}"}}'

        return AgentToolCall(tool_name=name, arguments=arguments, output=output)
