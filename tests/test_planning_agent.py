from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage

from app.agents.planning_agent import AgentServiceError, WedoraPlanningAgent
from app.config.settings import Settings
from app.rag.models import RetrievedChunk


@pytest.fixture
def settings() -> Settings:
    return Settings(google_api_key="test-key", google_model="gemini-2.0-flash")


def _tool_call_message(calls: list[tuple[str, dict]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{index}", "type": "tool_call"}
            for index, (name, args) in enumerate(calls)
        ],
    )


def _final_message(content: str) -> AIMessage:
    return AIMessage(content=content)


def _build_agent(settings: Settings, mock_chat_llm: MagicMock, retriever: MagicMock | None = None) -> tuple[WedoraPlanningAgent, MagicMock]:
    mock_llm = MagicMock()
    mock_chat_llm.return_value.bind_tools.return_value = mock_llm
    agent = WedoraPlanningAgent(settings, retriever or MagicMock())
    return agent, mock_llm


# ---- RAG-only questions -------------------------------------------------------------


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_rag_only_question_calls_knowledge_base_and_no_wedding_tools(
    mock_chat_llm: MagicMock, settings: Settings
) -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        RetrievedChunk(
            content="Tamil weddings include Oonjal, Kashi Yatra, and Mangalya Dharanam.",
            source_path="tamil_wedding/tamil_wedding_day_rituals.md",
            category="tamil_wedding",
            title="Tamil Wedding Day Rituals",
            chunk_index=0,
            distance=0.05,
        )
    ]
    agent, mock_llm = _build_agent(settings, mock_chat_llm, retriever)
    mock_llm.invoke.side_effect = [
        _tool_call_message([("search_wedding_knowledge_base", {"query": "Tamil wedding ceremonies"})]),
        _final_message("A traditional Tamil wedding includes Oonjal, Kashi Yatra, and Mangalya Dharanam."),
    ]

    result = agent.plan("What ceremonies should I include?")

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool_name == "search_wedding_knowledge_base"
    assert "Oonjal" in result.answer
    retriever.retrieve.assert_called_once()


# ---- tool-only questions -------------------------------------------------------------


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_tool_only_question_calls_catering_tool_and_no_knowledge_base(
    mock_chat_llm: MagicMock, settings: Settings
) -> None:
    retriever = MagicMock()
    agent, mock_llm = _build_agent(settings, mock_chat_llm, retriever)
    mock_llm.invoke.side_effect = [
        _tool_call_message(
            [("calculate_catering_cost", {"guest_count": 400, "cost_per_guest": 500, "number_of_meal_events": 1})]
        ),
        _final_message("Catering for 400 guests would cost approximately ₹200,000."),
    ]

    result = agent.plan("How much will catering cost for 400 guests?")

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool_name == "calculate_catering_cost"
    assert "200,000" in result.answer or "200000" in result.tool_calls[0].output
    retriever.retrieve.assert_not_called()


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_tool_only_question_calls_schedule_tool(mock_chat_llm: MagicMock, settings: Settings) -> None:
    agent, mock_llm = _build_agent(settings, mock_chat_llm)
    mock_llm.invoke.side_effect = [
        _tool_call_message(
            [
                (
                    "create_wedding_schedule",
                    {
                        "wedding_duration_days": 2,
                        "events": [{"name": "Muhurtham", "day": 2, "duration_minutes": 30}],
                    },
                )
            ]
        ),
        _final_message("Here is your two-day wedding schedule."),
    ]

    result = agent.plan("Create a two-day wedding schedule.")

    assert result.tool_calls[0].tool_name == "create_wedding_schedule"
    assert '"day": 2' in result.tool_calls[0].output


# ---- mixed RAG + tool questions -------------------------------------------------------


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_mixed_question_calls_both_knowledge_base_and_tools(mock_chat_llm: MagicMock, settings: Settings) -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        RetrievedChunk(
            content="Traditional Tamil weddings include Kashi Yatra, Oonjal, and Mangalya Dharanam.",
            source_path="tamil_wedding/tamil_wedding_day_rituals.md",
            category="tamil_wedding",
            title="Tamil Wedding Day Rituals",
            chunk_index=0,
            distance=0.05,
        )
    ]
    agent, mock_llm = _build_agent(settings, mock_chat_llm, retriever)

    mock_llm.invoke.side_effect = [
        _tool_call_message(
            [
                ("search_wedding_knowledge_base", {"query": "traditional South Indian wedding ceremonies"}),
                ("calculate_wedding_budget", {"total_budget": 1_000_000}),
            ]
        ),
        _final_message(
            "For a traditional South Indian wedding for 300 guests with a ₹10 lakh budget: "
            "include Kashi Yatra, Oonjal, and Mangalya Dharanam, and here's the budget breakdown..."
        ),
    ]

    result = agent.plan(
        "Plan a traditional South Indian wedding in Bangalore for 300 guests with a ₹10 lakh budget."
    )

    tool_names = {tc.tool_name for tc in result.tool_calls}
    assert tool_names == {"search_wedding_knowledge_base", "calculate_wedding_budget"}
    assert "Kashi Yatra" in result.answer
    retriever.retrieve.assert_called_once()


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_mixed_question_can_chain_tool_calls_across_multiple_rounds(
    mock_chat_llm: MagicMock, settings: Settings
) -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        RetrievedChunk(
            content="A South Indian wedding budget is often 30-35% catering, 15-20% venue.",
            source_path="wedding_planning/wedding_budget_allocation_guide.md",
            category="wedding_planning",
            title="Wedding Budget Allocation Guide",
            chunk_index=0,
            distance=0.1,
        )
    ]
    agent, mock_llm = _build_agent(settings, mock_chat_llm, retriever)

    mock_llm.invoke.side_effect = [
        _tool_call_message([("search_wedding_knowledge_base", {"query": "wedding budget allocation"})]),
        _tool_call_message([("calculate_wedding_budget", {"total_budget": 1_000_000})]),
        _final_message("Is my budget enough? Here's the breakdown based on typical allocations..."),
    ]

    result = agent.plan("Is my budget enough?")

    assert [tc.tool_name for tc in result.tool_calls] == [
        "search_wedding_knowledge_base",
        "calculate_wedding_budget",
    ]
    assert mock_llm.invoke.call_count == 3


# ---- no-tool, error handling, and safety behavior --------------------------------------


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_agent_returns_final_answer_immediately_when_no_tool_is_needed(
    mock_chat_llm: MagicMock, settings: Settings
) -> None:
    agent, mock_llm = _build_agent(settings, mock_chat_llm)
    mock_llm.invoke.return_value = _final_message("Congratulations on your upcoming wedding!")

    result = agent.plan("Congratulate me on my wedding.")

    assert result.answer == "Congratulations on your upcoming wedding!"
    assert result.tool_calls == []
    assert mock_llm.invoke.call_count == 1


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_agent_handles_unknown_tool_name_gracefully(mock_chat_llm: MagicMock, settings: Settings) -> None:
    agent, mock_llm = _build_agent(settings, mock_chat_llm)
    mock_llm.invoke.side_effect = [
        _tool_call_message([("delete_everything", {})]),
        _final_message("I can't do that."),
    ]

    result = agent.plan("Delete everything.")

    assert result.tool_calls[0].tool_name == "delete_everything"
    assert "Unknown tool" in result.tool_calls[0].output


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_agent_handles_invalid_tool_arguments_without_crashing(
    mock_chat_llm: MagicMock, settings: Settings
) -> None:
    agent, mock_llm = _build_agent(settings, mock_chat_llm)
    mock_llm.invoke.side_effect = [
        _tool_call_message([("calculate_wedding_budget", {})]),  # missing required total_budget
        _final_message("I need a total budget to proceed."),
    ]

    result = agent.plan("Create a wedding budget.")

    assert "error" in result.tool_calls[0].output.lower()
    assert result.answer == "I need a total budget to proceed."


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_agent_raises_after_exceeding_max_tool_call_rounds(mock_chat_llm: MagicMock, settings: Settings) -> None:
    mock_llm = MagicMock()
    mock_chat_llm.return_value.bind_tools.return_value = mock_llm
    agent = WedoraPlanningAgent(settings, MagicMock(), max_tool_call_rounds=2)

    endless = _tool_call_message([("check_weather", {"location": "Chennai", "forecast_date": "2026-12-05"})])
    mock_llm.invoke.side_effect = [endless, endless]

    with pytest.raises(AgentServiceError, match="maximum tool-call rounds"):
        agent.plan("Keep checking the weather forever.")


@patch("app.agents.planning_agent.ChatGoogleGenerativeAI")
def test_agent_wraps_llm_failures(mock_chat_llm: MagicMock, settings: Settings) -> None:
    mock_llm = MagicMock()
    mock_chat_llm.return_value.bind_tools.return_value = mock_llm
    mock_llm.invoke.side_effect = RuntimeError("provider unavailable")

    agent = WedoraPlanningAgent(settings, MagicMock())

    with pytest.raises(AgentServiceError):
        agent.plan("Plan my wedding.")
