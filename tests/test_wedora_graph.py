from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage

from app.config.settings import Settings
from app.graph.state import RequirementAnalysis
from app.graph.wedora_graph import WedoraPlanningGraph
from app.rag.models import RetrievedChunk


@pytest.fixture
def settings() -> Settings:
    return Settings(google_api_key="test-key", google_model="gemini-2.0-flash")


def _tool_call(call_id: str, name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _tool_call_message(calls: list[dict]) -> AIMessage:
    return AIMessage(content="", tool_calls=calls)


def _chunk(title: str, source_path: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        content=content, source_path=source_path, category="tamil_wedding", title=title, chunk_index=0, distance=0.05
    )


def _budget_and_catering_calls(total_budget: float, guest_count: int, cost_per_guest: float) -> list[dict]:
    return [
        _tool_call("c_budget", "calculate_wedding_budget", {"total_budget": total_budget}),
        _tool_call(
            "c_catering",
            "calculate_catering_cost",
            {"guest_count": guest_count, "cost_per_guest": cost_per_guest, "number_of_meal_events": 1},
        ),
    ]


# ---- RAG path -------------------------------------------------------------------


def test_rag_only_path_skips_tool_execution_and_optimization(settings: Settings) -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        _chunk("Tamil Wedding Day Rituals", "tamil_wedding/tamil_wedding_day_rituals.md", "Includes Oonjal, Kashi Yatra, Mangalya Dharanam.")
    ]

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            needs_rag=True, needs_tools=False, rag_query="Tamil wedding ceremonies"
        )
        mock_llm.invoke.return_value = AIMessage(content="Include Oonjal, Kashi Yatra, and Mangalya Dharanam.")

        graph = WedoraPlanningGraph(settings, retriever)
        result = graph.run("What ceremonies should I include?")

    assert result.node_log == ["analyze_requirements", "rag_research", "generate_wedding_plan", "validate_budget", "final_response"]
    assert result.tool_call_log == []
    assert result.budget_status == "not_applicable"
    assert "Oonjal" in result.final_response
    mock_llm.bind_tools.return_value.invoke.assert_not_called()


# ---- tool path -------------------------------------------------------------------


def test_tool_only_path_skips_rag(settings: Settings) -> None:
    retriever = MagicMock()

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            guest_count=400, cost_per_guest_estimate=500.0, meal_events=1, needs_rag=False, needs_tools=True
        )
        mock_llm.bind_tools.return_value.invoke.return_value = _tool_call_message(
            [_tool_call("c1", "calculate_catering_cost", {"guest_count": 400, "cost_per_guest": 500, "number_of_meal_events": 1})]
        )
        mock_llm.invoke.return_value = AIMessage(content="Catering for 400 guests costs ₹200,000.")

        graph = WedoraPlanningGraph(settings, retriever)
        result = graph.run("How much will catering cost for 400 guests?")

    assert result.node_log == ["analyze_requirements", "tool_execution", "generate_wedding_plan", "validate_budget", "final_response"]
    assert [t["tool_name"] for t in result.tool_call_log] == ["calculate_catering_cost"]
    retriever.retrieve.assert_not_called()
    assert "200,000" in result.final_response


# ---- mixed RAG + tool path --------------------------------------------------------


def test_mixed_path_calls_both_rag_and_tools_in_order(settings: Settings) -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        _chunk(
            "South Indian Wedding Traditions",
            "south_indian_traditions/south_indian_wedding_traditions_overview.md",
            "Muhurtham is the astrologically fixed auspicious time.",
        )
    ]

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            guest_count=300,
            total_budget=1_000_000,
            location="Bangalore",
            style="traditional South Indian",
            cost_per_guest_estimate=500.0,
            meal_events=1,
            needs_rag=True,
            needs_tools=True,
            rag_query="traditional South Indian wedding ceremonies",
        )
        mock_llm.bind_tools.return_value.invoke.return_value = _tool_call_message(
            _budget_and_catering_calls(1_000_000, 300, 500)
        )
        mock_llm.invoke.return_value = AIMessage(
            content="Here is a full plan: ceremonies grounded in tradition, plus your budget breakdown."
        )

        graph = WedoraPlanningGraph(settings, retriever)
        result = graph.run("Plan a traditional South Indian wedding in Bangalore for 300 guests with a ₹10 lakh budget.")

    assert result.node_log == [
        "analyze_requirements",
        "rag_research",
        "tool_execution",
        "generate_wedding_plan",
        "validate_budget",
        "final_response",
    ]
    assert {t["tool_name"] for t in result.tool_call_log} == {"calculate_wedding_budget", "calculate_catering_cost"}
    retriever.retrieve.assert_called_once()
    assert result.budget_status == "within_budget"


# ---- normal workflow / successful termination -------------------------------------


def test_normal_workflow_terminates_successfully_without_optimization(settings: Settings) -> None:
    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            guest_count=200, total_budget=800_000, cost_per_guest_estimate=400.0, meal_events=1,
            needs_rag=False, needs_tools=True,
        )
        mock_llm.bind_tools.return_value.invoke.return_value = _tool_call_message(
            _budget_and_catering_calls(800_000, 200, 400)
        )
        mock_llm.invoke.return_value = AIMessage(content="Final plan within budget.")

        graph = WedoraPlanningGraph(settings, MagicMock())
        result = graph.run("Plan a wedding for 200 guests with an 8 lakh budget.")

    assert result.final_response == "Final plan within budget."
    assert result.budget_status == "within_budget"
    assert result.optimization_count == 0
    assert result.node_log[-1] == "final_response"


# ---- over-budget optimisation -------------------------------------------------------


def test_over_budget_triggers_optimization_and_recalculates(settings: Settings) -> None:
    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            guest_count=100, total_budget=1_000_000, cost_per_guest_estimate=3500.0, meal_events=1,
            needs_rag=False, needs_tools=True,
        )
        # Round 1: over budget (350,000 > 320,000 catering allocation).
        # Round 2 (after 15% cost-per-guest cut to 2975): 297,500 <= 320,000 -> within budget.
        mock_llm.bind_tools.return_value.invoke.side_effect = [
            _tool_call_message(_budget_and_catering_calls(1_000_000, 100, 3500)),
            _tool_call_message(_budget_and_catering_calls(1_000_000, 100, 2975)),
        ]
        mock_llm.invoke.side_effect = [
            AIMessage(content="Draft plan (over budget)."),
            AIMessage(content="Optimized plan (within budget)."),
        ]

        graph = WedoraPlanningGraph(settings, MagicMock())
        result = graph.run("100 guests, ₹10 lakh budget, is it enough?")

    assert result.node_log == [
        "analyze_requirements",
        "tool_execution",
        "generate_wedding_plan",
        "validate_budget",
        "optimize_plan",
        "tool_execution",
        "generate_wedding_plan",
        "validate_budget",
        "final_response",
    ]
    assert result.optimization_count == 1
    assert result.budget_status == "within_budget"
    assert "optimized 1 time" in result.final_response
    assert len(result.tool_call_log) == 4  # 2 tool calls x 2 rounds (initial + recalculate)


# ---- maximum iteration protection --------------------------------------------------


def test_optimization_stops_at_max_iterations_and_terminates_gracefully(settings: Settings) -> None:
    def calls(cost_per_guest: float) -> AIMessage:
        return _tool_call_message(_budget_and_catering_calls(1_000_000, 500, cost_per_guest))

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            guest_count=500, total_budget=1_000_000, cost_per_guest_estimate=5000.0, meal_events=1,
            needs_rag=False, needs_tools=True,
        )
        # Always drastically over budget, however much cost-per-guest is reduced.
        mock_llm.bind_tools.return_value.invoke.side_effect = [
            calls(5000), calls(4250.0), calls(3612.5), calls(3070.63)
        ]
        mock_llm.invoke.side_effect = [AIMessage(content=f"plan v{i}") for i in range(1, 5)]

        graph = WedoraPlanningGraph(settings, MagicMock(), max_optimization_iterations=3)
        result = graph.run("500 guests, ₹10 lakh budget, plan catering.")

    assert result.optimization_count == 3
    assert result.budget_status == "over_budget"
    assert result.node_log.count("optimize_plan") == 3
    assert result.node_log[-1] == "final_response"
    assert "after 3 optimization attempt(s)" in result.final_response
    # Graph must terminate (not raise, not loop forever) — reaching here proves it did.


def test_optimization_does_not_exceed_a_custom_lower_iteration_limit(settings: Settings) -> None:
    def calls(cost_per_guest: float) -> AIMessage:
        return _tool_call_message(_budget_and_catering_calls(1_000_000, 500, cost_per_guest))

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            guest_count=500, total_budget=1_000_000, cost_per_guest_estimate=5000.0, meal_events=1,
            needs_rag=False, needs_tools=True,
        )
        mock_llm.bind_tools.return_value.invoke.side_effect = [calls(5000), calls(4250.0)]
        mock_llm.invoke.side_effect = [AIMessage(content="v1"), AIMessage(content="v2")]

        graph = WedoraPlanningGraph(settings, MagicMock(), max_optimization_iterations=1)
        result = graph.run("500 guests, ₹10 lakh budget.")

    assert result.optimization_count == 1
    assert mock_llm.bind_tools.return_value.invoke.call_count == 2


# ---- Stage 10: session memory integration -----------------------------------------


def test_memory_carries_budget_forward_when_a_later_turn_only_updates_guest_count(settings: Settings) -> None:
    """The exact example from Stage 10: budget stated first, guest count updated
    later — Wedora must remember the budget and recalculate with it."""
    from app.memory.requirements import WeddingRequirementsMemory

    memory = WeddingRequirementsMemory()

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value

        # Turn 1: "My wedding budget is ₹10 lakh." — only budget is mentioned.
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            total_budget=1_000_000, needs_rag=False, needs_tools=False
        )
        mock_llm.invoke.return_value = AIMessage(content="Got it — I've noted a ₹10 lakh budget.")

        graph = WedoraPlanningGraph(settings, MagicMock())
        first_result = graph.run("My wedding budget is ₹10 lakh.", memory=memory)

        assert first_result.requirements["total_budget"] == 1_000_000
        assert memory.total_budget == 1_000_000
        assert memory.guest_count is None

        # Turn 2: "Increase the guest count to 400." — budget is NOT restated.
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            guest_count=400, cost_per_guest_estimate=500.0, meal_events=1, needs_rag=False, needs_tools=True
        )
        mock_llm.bind_tools.return_value.invoke.return_value = _tool_call_message(
            _budget_and_catering_calls(1_000_000, 400, 500)
        )
        mock_llm.invoke.return_value = AIMessage(content="Updated to 400 guests; here is your recalculated plan.")

        second_result = graph.run("Increase the guest count to 400.", memory=memory)

    # The budget from turn 1 must still be present, merged with the new guest count.
    assert second_result.requirements["total_budget"] == 1_000_000
    assert second_result.requirements["guest_count"] == 400
    assert memory.total_budget == 1_000_000
    assert memory.guest_count == 400

    # The recalculation actually used the remembered budget, not a guessed one.
    budget_call = next(t for t in second_result.tool_call_log if t["tool_name"] == "calculate_wedding_budget")
    assert budget_call["arguments"]["total_budget"] == 1_000_000
    catering_call = next(t for t in second_result.tool_call_log if t["tool_name"] == "calculate_catering_cost")
    assert catering_call["arguments"]["guest_count"] == 400


def test_memory_accumulates_selected_options_across_turns(settings: Settings) -> None:
    from app.memory.requirements import WeddingRequirementsMemory

    memory = WeddingRequirementsMemory()

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value

        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            needs_rag=False,
            needs_tools=False,
            selected_option_updates={"venue": "Grand Kalyana Mandapam"},
        )
        mock_llm.invoke.return_value = AIMessage(content="Great choice on the venue!")

        graph = WedoraPlanningGraph(settings, MagicMock())
        graph.run("Let's go with the Grand Kalyana Mandapam for the venue.", memory=memory)

        assert memory.selected_options == {"venue": "Grand Kalyana Mandapam"}

        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            needs_rag=False,
            needs_tools=False,
            selected_option_updates={"catering_style": "banana leaf"},
        )
        mock_llm.invoke.return_value = AIMessage(content="Noted the catering style too.")

        result = graph.run("We'll do a traditional banana leaf catering style.", memory=memory)

    assert memory.selected_options == {
        "venue": "Grand Kalyana Mandapam",
        "catering_style": "banana leaf",
    }
    assert result.requirements["selected_options"] == memory.selected_options


def test_run_without_memory_behaves_as_a_fresh_stateless_call(settings: Settings) -> None:
    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            guest_count=400, needs_rag=False, needs_tools=False
        )
        mock_llm.invoke.return_value = AIMessage(content="Sure.")

        graph = WedoraPlanningGraph(settings, MagicMock())
        result = graph.run("Increase the guest count to 400.")

    assert result.requirements.get("total_budget") is None
    assert result.requirements["guest_count"] == 400
