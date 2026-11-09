"""Builds and runs the Wedora Planning Graph (Stage 9).

Required workflow:
    user request
    -> analyze requirements
    -> retrieve relevant knowledge when needed          (conditional)
    -> execute required tools                            (conditional)
    -> generate wedding plan
    -> validate budget
    -> if over budget: optimise -> recalculate (re-run tool_execution)
       -> regenerate plan -> validate again              (bounded loop)
    -> final response

"Recalculate" is implemented by looping back into the same tool_execution and
generate_wedding_plan nodes with updated requirements, rather than duplicating
their logic in a separate node.

Stage 10 adds optional session memory: pass a WeddingRequirementsMemory to
run() and requirements mentioned in earlier turns (budget, guest count, etc.)
are carried forward automatically — see analyze_requirements/_merge_requirements
in app/graph/nodes.py.
"""

from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.config.settings import Settings
from app.graph.nodes import DEFAULT_MAX_OPTIMIZATION_ITERATIONS, WedoraGraphNodes
from app.graph.state import WedoraGraphResult, WedoraGraphState
from app.memory.requirements import WeddingRequirementsMemory
from app.rag.retriever import DEFAULT_TOP_K, Retriever

logger = logging.getLogger(__name__)


def build_wedora_graph(nodes: WedoraGraphNodes) -> CompiledStateGraph:
    graph = StateGraph(WedoraGraphState)

    graph.add_node("analyze_requirements", nodes.analyze_requirements)
    graph.add_node("rag_research", nodes.rag_research)
    graph.add_node("tool_execution", nodes.tool_execution)
    graph.add_node("generate_wedding_plan", nodes.generate_wedding_plan)
    graph.add_node("validate_budget", nodes.validate_budget)
    graph.add_node("optimize_plan", nodes.optimize_plan)
    graph.add_node("final_response", nodes.final_response)

    graph.add_edge(START, "analyze_requirements")

    graph.add_conditional_edges(
        "analyze_requirements",
        nodes.route_after_requirements,
        {
            "rag_research": "rag_research",
            "tool_execution": "tool_execution",
            "generate_wedding_plan": "generate_wedding_plan",
        },
    )
    graph.add_conditional_edges(
        "rag_research",
        nodes.route_after_rag,
        {
            "tool_execution": "tool_execution",
            "generate_wedding_plan": "generate_wedding_plan",
        },
    )

    graph.add_edge("tool_execution", "generate_wedding_plan")
    graph.add_edge("generate_wedding_plan", "validate_budget")

    graph.add_conditional_edges(
        "validate_budget",
        nodes.route_after_budget_validation,
        {
            "optimize_plan": "optimize_plan",
            "final_response": "final_response",
        },
    )
    graph.add_edge("optimize_plan", "tool_execution")  # "recalculate"
    graph.add_edge("final_response", END)

    return graph.compile()


class WedoraPlanningGraph:
    """Public entry point: builds the compiled graph and runs it end to end."""

    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        max_optimization_iterations: int = DEFAULT_MAX_OPTIMIZATION_ITERATIONS,
        rag_top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._nodes = WedoraGraphNodes(settings, retriever, max_optimization_iterations, rag_top_k)
        self._compiled_graph = build_wedora_graph(self._nodes)

    def run(self, user_request: str, memory: WeddingRequirementsMemory | None = None) -> WedoraGraphResult:
        """Run the graph for one user message.

        If memory is given, requirements it already holds (e.g. a budget
        stated in an earlier turn) seed this run and are carried forward
        unless this message overrides them; the merged, updated requirements
        are written back into memory before returning, ready for the next turn.
        """
        known_requirements = memory.to_dict() if memory is not None else {}

        initial_state: WedoraGraphState = {
            "user_request": user_request,
            "known_requirements": known_requirements,
            "retrieved_knowledge": [],
            "tool_call_log": [],
            "node_log": [],
            "optimization_count": 0,
        }

        logger.info("Starting Wedora planning graph for request: %r", user_request)
        final_state = self._compiled_graph.invoke(initial_state)
        logger.info("Graph finished. node_log=%s", final_state.get("node_log", []))

        if memory is not None:
            memory.update(**final_state.get("requirements", {}))

        return WedoraGraphResult(
            final_response=final_state.get("final_response", ""),
            requirements=final_state.get("requirements", {}),
            budget_status=final_state.get("budget_status", "not_applicable"),
            budget_details=final_state.get("budget_details", {}),
            optimization_count=final_state.get("optimization_count", 0),
            tool_call_log=final_state.get("tool_call_log", []),
            retrieved_knowledge=final_state.get("retrieved_knowledge", []),
            node_log=final_state.get("node_log", []),
        )
