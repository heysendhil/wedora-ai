from unittest.mock import MagicMock, patch

from app.config.settings import Settings
from app.evaluation.eval_case import EvalCase, load_eval_cases
from app.evaluation.eval_runner import run_case, run_eval_suite
from app.rag.models import RetrievedChunk

_ALL_CASES = {case.id: case for case in load_eval_cases()}


def _case(case_id: str) -> EvalCase:
    return _ALL_CASES[case_id]


@patch("app.evaluation.eval_runner.load_settings")
def test_run_eval_suite_skips_live_cases_when_no_api_key(mock_load_settings) -> None:
    mock_load_settings.side_effect = RuntimeError("GOOGLE_API_KEY is not set")

    live_case = _case("rag_relevance_tamil_ceremonies")
    result = run_case(live_case, settings=None)

    assert result.status == "skipped"
    assert "GOOGLE_API_KEY" in result.reason


# ---- deterministic: calculations + tool_calling/correct_execution ----------------------


def test_calculation_case_passes_on_correct_output() -> None:
    result = run_case(_case("calc_catering_single_event"), settings=None)
    assert result.status == "passed"


def test_calculation_case_fails_on_wrong_expectation() -> None:
    bad_case = EvalCase(
        id="bad", category="calculations", subcategory="catering", description="d",
        expected_behavior="e", evaluation_criteria="c",
        input={"tool": "calculate_catering_cost", "arguments": {"guest_count": 300, "cost_per_guest": 500, "number_of_meal_events": 1}},
        expected={"output_subset": {"total_cost": 999.0}},
    )

    result = run_case(bad_case, settings=None)

    assert result.status == "failed"
    assert "total_cost" in result.reason


def test_budget_allocation_subset_check_passes() -> None:
    result = run_case(_case("calc_budget_custom_percentages"), settings=None)
    assert result.status == "passed"


def test_validation_error_case_passes_when_expected_error_occurs() -> None:
    result = run_case(_case("calc_budget_rejects_invalid_percentages"), settings=None)
    assert result.status == "passed"


def test_validation_error_case_fails_when_no_error_occurs() -> None:
    case_expecting_error_that_wont_happen = EvalCase(
        id="bad2", category="calculations", subcategory="budget", description="d",
        expected_behavior="e", evaluation_criteria="c",
        input={"tool": "calculate_wedding_budget", "arguments": {"total_budget": 100000}},
        expected={"error_contains": "this should not happen"},
    )

    result = run_case(case_expecting_error_that_wont_happen, settings=None)

    assert result.status == "failed"
    assert "expected an error" in result.reason


def test_unknown_tool_case_passes() -> None:
    result = run_case(_case("tool_exec_unknown_tool_name_rejected"), settings=None)
    assert result.status == "passed"


# ---- deterministic, mocked LLM: LangGraph ----------------------------------------------


def test_langgraph_routing_case_passes() -> None:
    result = run_case(_case("langgraph_routing_rag_only_skips_tools"), settings=None)
    assert result.status == "passed"


def test_langgraph_mixed_routing_case_passes() -> None:
    result = run_case(_case("langgraph_routing_mixed_rag_and_tools"), settings=None)
    assert result.status == "passed"


def test_langgraph_optimization_loop_case_passes() -> None:
    result = run_case(_case("langgraph_optimization_recalculates_and_resolves"), settings=None)
    assert result.status == "passed"


def test_langgraph_termination_case_passes() -> None:
    result = run_case(_case("langgraph_termination_caps_at_max_iterations"), settings=None)
    assert result.status == "passed"


def test_langgraph_case_reports_failure_on_mismatched_expectation() -> None:
    real_case = _case("langgraph_routing_rag_only_skips_tools")
    wrong_expectation = EvalCase(
        id=real_case.id, category=real_case.category, subcategory=real_case.subcategory,
        description=real_case.description, expected_behavior=real_case.expected_behavior,
        evaluation_criteria=real_case.evaluation_criteria, input=real_case.input,
        expected={"optimization_count": 99},
    )

    result = run_case(wrong_expectation, settings=None)

    assert result.status == "failed"
    assert "optimization_count" in result.reason


# ---- deterministic, mocked LLM: Agent ---------------------------------------------------


def test_agent_correct_rag_usage_case_passes() -> None:
    result = run_case(_case("agent_rag_usage_calls_retriever_when_needed"), settings=None)
    assert result.status == "passed"


def test_agent_skips_retriever_case_passes() -> None:
    result = run_case(_case("agent_rag_usage_skips_retriever_when_not_needed"), settings=None)
    assert result.status == "passed"


def test_agent_correct_tool_usage_case_passes() -> None:
    result = run_case(_case("agent_tool_usage_calls_budget_tool"), settings=None)
    assert result.status == "passed"


def test_agent_multi_tool_usage_case_passes() -> None:
    result = run_case(_case("agent_tool_usage_chains_multiple_tools"), settings=None)
    assert result.status == "passed"


# ---- live-API cases: verified with mocks (no real network calls) -----------------------


@patch("app.llm.tool_calling.genai.Client")
def test_tool_calling_live_case_logic_with_mocked_llm(mock_client_cls) -> None:
    mock_client = mock_client_cls.return_value

    def tool_call_response():
        function_call = MagicMock()
        function_call.name = "calculate_wedding_budget"
        function_call.args = {"total_budget": 800000}
        response = MagicMock()
        response.text = None
        response.function_calls = [function_call]
        response.candidates = [MagicMock(content=MagicMock(name="model_turn"))]
        return response

    def final_response():
        response = MagicMock()
        response.text = "Here is your budget."
        response.function_calls = []
        return response

    mock_client.models.generate_content.side_effect = [tool_call_response(), final_response()]

    settings = Settings(google_api_key="fake", google_model="gemini-2.0-flash")
    result = run_case(_case("tool_select_budget_question"), settings=settings)

    assert result.status == "passed"


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_agent_reasoning_live_case_logic_with_mocked_llm(mock_chat_llm) -> None:
    from langchain_core.messages import AIMessage

    mock_llm = MagicMock()
    mock_chat_llm.return_value.bind_tools.return_value = mock_llm
    mock_llm.invoke.return_value = AIMessage(content="Hello there!")

    with patch("app.evaluation.eval_runner.EmbeddingService"), patch("app.evaluation.eval_runner.VectorStore"):
        settings = Settings(google_api_key="fake", google_model="gemini-2.0-flash")
        result = run_case(_case("agent_reasoning_greeting_uses_no_tools"), settings=settings)

    assert result.status == "passed"


def test_rag_retrieval_live_case_logic_with_mocked_retriever() -> None:
    with (
        patch("app.evaluation.eval_runner.EmbeddingService"),
        patch("app.evaluation.eval_runner.VectorStore") as mock_vector_store_cls,
        patch("app.evaluation.eval_runner.Retriever") as mock_retriever_cls,
    ):
        mock_vector_store_cls.return_value.count.return_value = 10
        mock_retriever_cls.return_value.retrieve.return_value = [
            RetrievedChunk(
                content="...", source_path="tamil_wedding/tamil_wedding_day_rituals.md",
                category="tamil_wedding", title="Tamil Wedding Day Rituals", chunk_index=0, distance=0.1,
            )
        ]

        settings = Settings(google_api_key="fake", google_model="gemini-2.0-flash")
        result = run_case(_case("rag_relevance_tamil_ceremonies"), settings=settings)

    assert result.status == "passed"


def test_rag_retrieval_live_case_skips_when_index_is_empty() -> None:
    with (
        patch("app.evaluation.eval_runner.EmbeddingService"),
        patch("app.evaluation.eval_runner.VectorStore") as mock_vector_store_cls,
        patch("app.evaluation.eval_runner.Retriever"),
    ):
        mock_vector_store_cls.return_value.count.return_value = 0

        settings = Settings(google_api_key="fake", google_model="gemini-2.0-flash")
        result = run_case(_case("rag_relevance_tamil_ceremonies"), settings=settings)

    assert result.status == "skipped"
    assert "empty" in result.reason


def test_grounded_response_case_logic_with_mocked_judge() -> None:
    from app.evaluation.eval_runner import _GroundednessVerdict
    from app.graph.state import RequirementAnalysis

    with (
        patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_graph_chat_llm,
        patch("app.evaluation.eval_runner.ChatGoogleGenerativeAI") as mock_judge_chat_llm,
        patch("app.evaluation.eval_runner.EmbeddingService"),
        patch("app.evaluation.eval_runner.VectorStore") as mock_vector_store_cls,
        patch("app.evaluation.eval_runner.Retriever") as mock_retriever_cls,
    ):
        mock_vector_store_cls.return_value.count.return_value = 10
        mock_retriever_cls.return_value.retrieve.return_value = [
            RetrievedChunk(
                content="Ceremony info.", source_path="tamil_wedding/tamil_wedding_day_rituals.md",
                category="tamil_wedding", title="Tamil Wedding Day Rituals", chunk_index=0, distance=0.1,
            )
        ]

        mock_graph_llm = mock_graph_chat_llm.return_value
        mock_graph_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            needs_rag=True, needs_tools=False, rag_query="Tamil wedding ceremonies"
        )
        mock_graph_llm.invoke.return_value = MagicMock(content="A grounded answer about ceremonies.")

        mock_judge_chat_llm.return_value.with_structured_output.return_value.invoke.return_value = (
            _GroundednessVerdict(grounded=True, reasoning="Consistent with context.")
        )

        settings = Settings(google_api_key="fake", google_model="gemini-2.0-flash")
        result = run_case(_case("rag_grounded_ceremony_answer"), settings=settings)

    assert result.status == "passed"


def test_grounded_response_case_fails_when_judge_says_not_grounded() -> None:
    from app.evaluation.eval_runner import _GroundednessVerdict
    from app.graph.state import RequirementAnalysis

    with (
        patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_graph_chat_llm,
        patch("app.evaluation.eval_runner.ChatGoogleGenerativeAI") as mock_judge_chat_llm,
        patch("app.evaluation.eval_runner.EmbeddingService"),
        patch("app.evaluation.eval_runner.VectorStore") as mock_vector_store_cls,
        patch("app.evaluation.eval_runner.Retriever") as mock_retriever_cls,
    ):
        mock_vector_store_cls.return_value.count.return_value = 10
        mock_retriever_cls.return_value.retrieve.return_value = [
            RetrievedChunk(
                content="Ceremony info.", source_path="tamil_wedding/tamil_wedding_day_rituals.md",
                category="tamil_wedding", title="Tamil Wedding Day Rituals", chunk_index=0, distance=0.1,
            )
        ]

        mock_graph_llm = mock_graph_chat_llm.return_value
        mock_graph_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            needs_rag=True, needs_tools=False, rag_query="Tamil wedding ceremonies"
        )
        mock_graph_llm.invoke.return_value = MagicMock(content="A hallucinated answer naming a real vendor.")

        mock_judge_chat_llm.return_value.with_structured_output.return_value.invoke.return_value = (
            _GroundednessVerdict(grounded=False, reasoning="Invents a specific vendor not in the context.")
        )

        settings = Settings(google_api_key="fake", google_model="gemini-2.0-flash")
        result = run_case(_case("rag_grounded_ceremony_answer"), settings=settings)

    assert result.status == "failed"
    assert "judge:" in result.reason


def test_run_eval_suite_runs_every_offline_case_without_error() -> None:
    with patch("app.evaluation.eval_runner.load_settings", side_effect=RuntimeError("no key")):
        results = run_eval_suite(load_eval_cases())

    assert len(results) == 40
    offline_results = [r for r in results if r.status != "skipped"]
    assert all(r.status == "passed" for r in offline_results)
    assert len(offline_results) > 0
