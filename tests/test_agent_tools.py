from unittest.mock import MagicMock

from app.agents.tools import build_agent_tools
from app.rag.models import RetrievedChunk


def _make_retriever_with_chunk() -> MagicMock:
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        RetrievedChunk(
            content="Oonjal is a swing ceremony where the couple is seated together.",
            source_path="tamil_wedding/tamil_wedding_day_rituals.md",
            category="tamil_wedding",
            title="Tamil Wedding Day Rituals",
            chunk_index=0,
            distance=0.05,
        )
    ]
    return retriever


def test_build_agent_tools_returns_rag_tool_plus_eight_wedding_tools() -> None:
    tools = build_agent_tools(MagicMock())

    names = {tool.name for tool in tools}
    assert names == {
        "search_wedding_knowledge_base",
        "calculate_wedding_budget",
        "calculate_catering_cost",
        "calculate_guest_capacity",
        "create_wedding_schedule",
        "create_shopping_list",
        "compare_venue_options",
        "calculate_travel_cost",
        "check_weather",
    }


def test_knowledge_base_tool_formats_retrieved_chunks_with_sources() -> None:
    retriever = _make_retriever_with_chunk()
    tools = {tool.name: tool for tool in build_agent_tools(retriever)}

    output = tools["search_wedding_knowledge_base"].invoke({"query": "Tamil wedding ceremonies"})

    retriever.retrieve.assert_called_once()
    assert "Oonjal is a swing ceremony" in output
    assert "tamil_wedding/tamil_wedding_day_rituals.md" in output


def test_knowledge_base_tool_handles_no_results() -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = []
    tools = {tool.name: tool for tool in build_agent_tools(retriever)}

    output = tools["search_wedding_knowledge_base"].invoke({"query": "anything"})

    assert "No relevant information" in output


def test_budget_tool_wrapper_returns_json_result() -> None:
    tools = {tool.name: tool for tool in build_agent_tools(MagicMock())}

    output = tools["calculate_wedding_budget"].invoke({"total_budget": 1_000_000})

    assert '"total_budget": 1000000' in output
    assert '"category": "catering"' in output


def test_budget_tool_wrapper_returns_error_json_on_invalid_business_input() -> None:
    tools = {tool.name: tool for tool in build_agent_tools(MagicMock())}

    output = tools["calculate_wedding_budget"].invoke({"total_budget": -5})

    assert '"error"' in output


def test_schedule_tool_wrapper_handles_nested_event_list() -> None:
    tools = {tool.name: tool for tool in build_agent_tools(MagicMock())}

    output = tools["create_wedding_schedule"].invoke(
        {
            "wedding_duration_days": 1,
            "events": [{"name": "Muhurtham", "day": 1, "duration_minutes": 30, "preferred_start_time": "07:00"}],
        }
    )

    assert '"start_time": "07:00:00"' in output


def test_catering_tool_wrapper_via_agent_tools() -> None:
    tools = {tool.name: tool for tool in build_agent_tools(MagicMock())}

    output = tools["calculate_catering_cost"].invoke(
        {"guest_count": 400, "cost_per_guest": 500, "number_of_meal_events": 1}
    )

    assert '"total_cost": 200000.0' in output
