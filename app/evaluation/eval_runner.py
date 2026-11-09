"""Runs Wedora's Stage 13 evaluation cases against the real system.

Dispatch by case category/subcategory:

- calculations, tool_calling/correct_execution — call app.tools.registry.execute_tool()
  directly with the case's given arguments and check the output. Fully
  deterministic, no LLM involved at all.
- langgraph/* — build a real WedoraPlanningGraph (Stage 9) with
  ChatGoogleGenerativeAI mocked to return the case's scripted
  requirement-analysis/tool-call/answer sequence, then check the graph's own
  routing/loop/termination logic deterministically. No live API call — this
  is testing OUR control flow, not the LLM's judgment.
- agent/correct_rag_usage, agent/correct_tool_usage — same idea against the
  Stage 8 WedoraPlanningAgent.
- rag/retrieval_relevance, rag/source_correctness — real Retriever (needs a
  real GOOGLE_API_KEY for embeddings), checked deterministically against
  expected_source.
- tool_calling/correct_tool_selection, tool_calling/correct_arguments,
  agent/appropriate_reasoning_path — real LLM call (Stage 7 ToolCallingLLMService
  or Stage 8 WedoraPlanningAgent), because these test the LLM's own decision;
  graded deterministically against the expected tool/arguments/usage pattern.
- rag/grounded_responses — real graph run, then a real LLM-judge call, since
  "is this text faithful to the retrieved context" has no deterministic proxy.

Any case with requires_live_api=True is skipped (not failed) when no
GOOGLE_API_KEY is configured.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from app.config.settings import Settings, load_settings
from app.evaluation.eval_case import EvalCase
from app.evaluation.eval_result import EvalResult
from app.graph.state import RequirementAnalysis
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.tools.errors import ToolExecutionError, ToolInputError
from app.tools.registry import execute_tool

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_EVAL_API_KEY = "eval-runner-test-key"  # only ever used with a mocked ChatGoogleGenerativeAI


def _result(case: EvalCase, status: str, reason: str = "") -> EvalResult:
    return EvalResult(case_id=case.id, category=case.category, subcategory=case.subcategory, status=status, reason=reason)


def _mismatches_from(actual: dict, expected_subset: dict) -> list[str]:
    return [f"{key}: expected {value!r}, got {actual.get(key)!r}" for key, value in expected_subset.items() if actual.get(key) != value]


# ---- fully deterministic: direct tool execution (calculations + tool_calling/correct_execution) ----


def _run_deterministic_tool_case(case: EvalCase) -> EvalResult:
    tool_name = case.input["tool"]
    arguments = case.input["arguments"]
    expected_error_contains = case.expected.get("error_contains")

    try:
        output = execute_tool(tool_name, arguments)
    except (ToolInputError, ToolExecutionError) as exc:
        if expected_error_contains and expected_error_contains in str(exc):
            return _result(case, "passed")
        return _result(case, "failed", f"unexpected error from '{tool_name}': {exc}")

    if expected_error_contains:
        return _result(case, "failed", f"expected an error containing {expected_error_contains!r}, but '{tool_name}' succeeded")

    mismatches = _mismatches_from(output, case.expected.get("output_subset", {}))

    for expected_allocation in case.expected.get("allocations_subset", []):
        match = next(
            (a for a in output.get("allocations", []) if a["category"] == expected_allocation["category"]), None
        )
        if match is None:
            mismatches.append(f"no allocation found for category '{expected_allocation['category']}'")
        elif match["amount"] != expected_allocation["amount"]:
            mismatches.append(
                f"allocation '{expected_allocation['category']}': "
                f"expected amount {expected_allocation['amount']}, got {match['amount']}"
            )

    if mismatches:
        return _result(case, "failed", "; ".join(mismatches))
    return _result(case, "passed")


# ---- deterministic, mocked LLM: LangGraph routing/optimization/termination ----


def _mock_tool_call_message(round_calls: list[dict]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": call["name"], "args": call["args"], "id": f"call_{index}", "type": "tool_call"}
            for index, call in enumerate(round_calls)
        ],
    )


def _run_langgraph_mocked_case(case: EvalCase) -> EvalResult:
    from app.graph.wedora_graph import WedoraPlanningGraph  # local import: avoid pulling in langgraph for pure-tool cases

    settings = Settings(google_api_key=_EVAL_API_KEY, google_model="gemini-2.0-flash")

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            **case.input.get("mock_requirement_analysis", {"needs_rag": False, "needs_tools": False})
        )

        tool_call_rounds = case.input.get("mock_tool_call_rounds", [])
        if tool_call_rounds:
            mock_llm.bind_tools.return_value.invoke.side_effect = [
                _mock_tool_call_message(round_calls) for round_calls in tool_call_rounds
            ]

        final_answers = case.input.get("mock_final_answers", ["An answer."])
        mock_llm.invoke.side_effect = [AIMessage(content=answer) for answer in final_answers]

        kwargs = {}
        if "max_optimization_iterations" in case.input:
            kwargs["max_optimization_iterations"] = case.input["max_optimization_iterations"]

        retriever = MagicMock()
        retriever.retrieve.return_value = []  # routing/loop cases only need rag_research to not crash

        try:
            graph = WedoraPlanningGraph(settings, retriever, **kwargs)
            outcome = graph.run(case.input["message"])
        except Exception as exc:  # noqa: BLE001 - report as a failed case, not a crashed eval run
            return _result(case, "failed", f"unexpected exception: {exc}")

    mismatches = []
    if "node_log" in case.expected and outcome.node_log != case.expected["node_log"]:
        mismatches.append(f"node_log: expected {case.expected['node_log']}, got {outcome.node_log}")
    if "optimization_count" in case.expected and outcome.optimization_count != case.expected["optimization_count"]:
        mismatches.append(
            f"optimization_count: expected {case.expected['optimization_count']}, got {outcome.optimization_count}"
        )
    if "budget_status" in case.expected and outcome.budget_status != case.expected["budget_status"]:
        mismatches.append(f"budget_status: expected {case.expected['budget_status']!r}, got {outcome.budget_status!r}")
    if "tools_used" in case.expected:
        actual_tools = [entry["tool_name"] for entry in outcome.tool_call_log]
        if actual_tools != case.expected["tools_used"]:
            mismatches.append(f"tools_used: expected {case.expected['tools_used']}, got {actual_tools}")

    if mismatches:
        return _result(case, "failed", "; ".join(mismatches))
    return _result(case, "passed")


# ---- deterministic, mocked LLM: Agent RAG/tool usage ----


def _run_agent_mocked_case(case: EvalCase) -> EvalResult:
    from app.agents.planning_agent import WedoraPlanningAgent  # local import: mirrors langgraph case above

    settings = Settings(google_api_key=_EVAL_API_KEY, google_model="gemini-2.0-flash")
    retriever = MagicMock()

    with patch("app.agents.planning_agent.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = MagicMock()
        mock_chat_llm.return_value.bind_tools.return_value = mock_llm

        responses = [_mock_tool_call_message(round_calls) for round_calls in case.input.get("mock_tool_call_rounds", [])]
        responses.append(AIMessage(content=case.input.get("mock_final_answer", "An answer.")))
        mock_llm.invoke.side_effect = responses

        try:
            agent = WedoraPlanningAgent(settings, retriever)
            outcome = agent.plan(case.input["message"])
        except Exception as exc:  # noqa: BLE001
            return _result(case, "failed", f"unexpected exception: {exc}")

    mismatches = []
    actual_tools = [entry.tool_name for entry in outcome.tool_calls]
    if "tools_used" in case.expected and actual_tools != case.expected["tools_used"]:
        mismatches.append(f"tools_used: expected {case.expected['tools_used']}, got {actual_tools}")

    retriever_was_called = retriever.retrieve.called
    if case.expected.get("retriever_called") is True and not retriever_was_called:
        mismatches.append("expected the knowledge-base retriever to be called, but it wasn't")
    if case.expected.get("retriever_called") is False and retriever_was_called:
        mismatches.append("expected the knowledge-base retriever NOT to be called, but it was")

    if mismatches:
        return _result(case, "failed", "; ".join(mismatches))
    return _result(case, "passed")


# ---- live API required: RAG retrieval quality ----


def _build_retriever(settings: Settings) -> Retriever:
    persist_dir = PROJECT_ROOT / settings.chroma_persist_dir
    vector_store = VectorStore(persist_dir=persist_dir, collection_name=settings.chroma_collection_name)
    return Retriever(EmbeddingService(settings), vector_store), vector_store


def _run_rag_retrieval_case(case: EvalCase, settings: Settings) -> EvalResult:
    retriever, vector_store = _build_retriever(settings)
    if vector_store.count() == 0:
        return _result(case, "skipped", "knowledge base index is empty — run scripts/build_knowledge_base.py first")

    chunks = retriever.retrieve(case.input["query"], top_k=case.input.get("top_k", 4))
    retrieved_sources = {chunk.source_path for chunk in chunks}
    expected_sources = set(case.expected_source or [])

    if not (expected_sources & retrieved_sources):
        return _result(case, "failed", f"expected one of {sorted(expected_sources)}, got {sorted(retrieved_sources)}")
    return _result(case, "passed")


# ---- live API required: tool selection / arguments (Stage 7) ----


def _run_tool_calling_live_case(case: EvalCase, settings: Settings) -> EvalResult:
    from app.llm.tool_calling import ToolCallingLLMService  # local import: keeps this module light for offline cases

    service = ToolCallingLLMService(settings)
    outcome = service.run(case.input["message"])
    executed = {entry.tool_name: entry.arguments for entry in outcome.tool_calls if entry.succeeded}

    if case.expected_tool not in executed:
        return _result(case, "failed", f"expected tool '{case.expected_tool}' to be called; actually called: {list(executed)}")

    mismatches = _mismatches_from(executed[case.expected_tool], case.expected.get("arguments_subset", {}))
    if mismatches:
        return _result(case, "failed", "; ".join(mismatches))
    return _result(case, "passed")


# ---- live API required: agent reasoning path (Stage 8) ----


def _run_agent_reasoning_live_case(case: EvalCase, settings: Settings) -> EvalResult:
    from app.agents.planning_agent import WedoraPlanningAgent  # local import: mirrors tool-calling case above

    retriever, _ = _build_retriever(settings)
    agent = WedoraPlanningAgent(settings, retriever)
    outcome = agent.plan(case.input["message"])
    actual_tools = {entry.tool_name for entry in outcome.tool_calls}

    mismatches = [
        f"expected '{expected_tool}' to be used, wasn't"
        for expected_tool in case.expected.get("expects_tools_used", [])
        if expected_tool not in actual_tools
    ]
    if case.expected.get("expects_no_tools") and actual_tools:
        mismatches.append(f"expected no tools to be used, but got: {sorted(actual_tools)}")

    if mismatches:
        return _result(case, "failed", "; ".join(mismatches))
    return _result(case, "passed")


# ---- live API required, LLM-judged: grounded responses (Stage 9) ----


class _GroundednessVerdict(BaseModel):
    grounded: bool = Field(
        description="True if the response is faithful to the retrieved context: it doesn't "
        "contradict it or invent specific facts (ritual names/sequences, vendor or business "
        "names) beyond what the context or reasonable general knowledge supports."
    )
    reasoning: str = Field(description="One or two sentences justifying the verdict.")


_JUDGE_SYSTEM_PROMPT = (
    "You are grading whether a wedding-planning assistant's response is grounded in the "
    "retrieved knowledge-base context it was given. General, reasonable planning advice not "
    "directly from the context is acceptable as long as it isn't presented as a specific "
    "factual claim the context doesn't support."
)


def _run_grounded_response_case(case: EvalCase, settings: Settings) -> EvalResult:
    from app.graph.wedora_graph import WedoraPlanningGraph  # local import: mirrors langgraph case above

    retriever, vector_store = _build_retriever(settings)
    if vector_store.count() == 0:
        return _result(case, "skipped", "knowledge base index is empty — run scripts/build_knowledge_base.py first")

    graph = WedoraPlanningGraph(settings, retriever)
    outcome = graph.run(case.input["message"])

    if not outcome.retrieved_knowledge:
        return _result(case, "failed", "no knowledge-base context was retrieved to ground the response in")

    judge_llm = ChatGoogleGenerativeAI(
        model=settings.google_model, google_api_key=settings.google_api_key
    ).with_structured_output(_GroundednessVerdict)
    context = "\n\n".join(outcome.retrieved_knowledge)
    verdict: _GroundednessVerdict = judge_llm.invoke(
        [
            SystemMessage(content=_JUDGE_SYSTEM_PROMPT),
            HumanMessage(content=f"Retrieved context:\n{context}\n\nResponse to grade:\n{outcome.final_response}"),
        ]
    )

    if not verdict.grounded:
        return _result(case, "failed", f"judge: {verdict.reasoning}")
    return _result(case, "passed")


# ---- dispatch ----


def run_case(case: EvalCase, settings: Settings | None) -> EvalResult:
    if case.requires_live_api and settings is None:
        return _result(case, "skipped", "requires a configured GOOGLE_API_KEY")

    try:
        if case.category == "calculations" or case.subcategory == "correct_execution":
            return _run_deterministic_tool_case(case)
        if case.category == "langgraph":
            return _run_langgraph_mocked_case(case)
        if case.category == "agent" and case.requires_live_api:
            return _run_agent_reasoning_live_case(case, settings)  # type: ignore[arg-type]
        if case.category == "agent":
            return _run_agent_mocked_case(case)
        if case.category == "tool_calling" and case.requires_live_api:
            return _run_tool_calling_live_case(case, settings)  # type: ignore[arg-type]
        if case.category == "rag" and case.evaluation_method == "llm_judge":
            return _run_grounded_response_case(case, settings)  # type: ignore[arg-type]
        if case.category == "rag":
            return _run_rag_retrieval_case(case, settings)  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001 - one bad case must not abort the whole eval run
        logger.exception("Eval case '%s' raised an unexpected error", case.id)
        return _result(case, "failed", f"unexpected error: {exc}")

    return _result(case, "failed", f"no runner registered for category={case.category!r} subcategory={case.subcategory!r}")


def run_eval_suite(cases: list[EvalCase]) -> list[EvalResult]:
    """Run every case, loading Settings once (None if no API key is configured)."""
    try:
        settings = load_settings()
    except RuntimeError:
        settings = None

    return [run_case(case, settings) for case in cases]
