from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from app.common.errors import sanitize_error_message
from app.graph.state import RequirementAnalysis

MAIN_PY = Path(__file__).resolve().parent.parent / "main.py"


@pytest.fixture(autouse=True)
def _clear_streamlit_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-test-key")
    st.cache_resource.clear()


def _tool_call(call_id: str, name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _tool_call_message(calls: list[dict]) -> AIMessage:
    return AIMessage(content="", tool_calls=calls)


def test_sanitize_error_message_redacts_api_key_like_strings() -> None:
    message = "Incorrect API key provided: sk-test-abcdef1234567890. See docs."

    sanitized = sanitize_error_message(message)

    assert "sk-test-abcdef1234567890" not in sanitized
    assert "[api key redacted]" in sanitized


def test_app_loads_without_exceptions_and_renders_all_sections() -> None:
    at = AppTest.from_file(str(MAIN_PY))
    at.run(timeout=30)

    assert not at.exception
    assert [t.value for t in at.title] == ["WEDORA"]

    tab_labels = [tab.label for tab in at.tabs]
    assert tab_labels == [
        ":material/dashboard: Overview",
        ":material/payments: Budget",
        ":material/restaurant: Catering",
        ":material/shopping_cart: Shopping list",
        ":material/auto_awesome: Recommendations",
        ":material/chat: Chat",
    ]

    sidebar_labels = {w.label for w in [*at.sidebar.date_input, *at.sidebar.text_input, *at.sidebar.number_input, *at.sidebar.selectbox]}
    assert {"Wedding date", "Location", "Guest count", "Total budget (₹)", "Wedding style", "Food preference", "Wedding duration (days)"} <= sidebar_labels

    assert len(at.chat_input) == 1
    # No API key should ever appear anywhere in the rendered page.
    rendered_text = " ".join(
        el.value for el in [*at.caption, *at.markdown, *at.text, *at.title] if isinstance(el.value, str)
    )
    assert "AIza-test-key" not in rendered_text


@patch("app.graph.nodes.ChatGoogleGenerativeAI")
def test_sidebar_form_submission_updates_memory_and_overview_tab(mock_chat_llm: MagicMock) -> None:
    mock_llm = mock_chat_llm.return_value
    mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
        guest_count=300, needs_rag=False, needs_tools=False,
    )
    mock_llm.invoke.return_value = AIMessage(content="Here is your wedding plan.")

    at = AppTest.from_file(str(MAIN_PY))
    at.run(timeout=30)

    at.sidebar.number_input(key="sb_guest_count").set_value(300)
    at.sidebar.number_input(key="sb_total_budget").set_value(1_000_000.0)
    at.sidebar.selectbox(key="sb_location").set_value("Bangalore")

    submit_button = next(b for b in at.sidebar.button if "Apply details" in b.label)
    submit_button.click()
    at.run(timeout=30)

    assert not at.exception
    assert at.session_state.memory.guest_count == 300
    assert at.session_state.memory.total_budget == 1_000_000.0
    assert at.session_state.memory.location == "Bangalore"

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Guest count"] == "300"
    assert metrics["Location"] == "Bangalore"


@patch("app.graph.nodes.ChatGoogleGenerativeAI")
def test_reset_session_button_clears_state(mock_chat_llm: MagicMock) -> None:
    mock_llm = mock_chat_llm.return_value
    mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
        guest_count=300, needs_rag=False, needs_tools=False,
    )
    mock_llm.invoke.return_value = AIMessage(content="Here is your wedding plan.")

    at = AppTest.from_file(str(MAIN_PY))
    at.run(timeout=30)

    at.sidebar.number_input(key="sb_guest_count").set_value(300)
    next(b for b in at.sidebar.button if "Apply details" in b.label).click()
    at.run(timeout=30)
    assert at.session_state.memory.guest_count == 300

    next(b for b in at.sidebar.button if "Reset session" in b.label).click()
    at.run(timeout=30)

    assert not at.exception
    assert at.session_state.memory.guest_count is None
    assert at.session_state.messages == []


@patch("app.graph.nodes.ChatGoogleGenerativeAI")
def test_chat_failure_is_shown_gracefully_without_crashing_the_app(mock_chat_llm: MagicMock) -> None:
    mock_llm = mock_chat_llm.return_value
    mock_llm.with_structured_output.return_value.invoke.side_effect = RuntimeError("provider unavailable")

    at = AppTest.from_file(str(MAIN_PY))
    at.run(timeout=30)

    at.chat_input[0].set_value("Plan my wedding.")
    at.run(timeout=30)

    assert not at.exception  # the app itself must not crash
    messages = at.session_state.messages
    assert messages[-1]["role"] == "assistant"
    assert "something went wrong" in messages[-1]["content"]


@patch("app.graph.nodes.ChatGoogleGenerativeAI")
def test_chat_success_populates_budget_tab_and_recommendations(mock_chat_llm: MagicMock) -> None:
    mock_llm = mock_chat_llm.return_value
    mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
        guest_count=300, total_budget=1_000_000, cost_per_guest_estimate=500.0, meal_events=1,
        needs_rag=False, needs_tools=True,
    )
    mock_llm.bind_tools.return_value.invoke.return_value = _tool_call_message(
        [
            _tool_call("c1", "calculate_wedding_budget", {"total_budget": 1_000_000}),
            _tool_call(
                "c2", "calculate_catering_cost",
                {"guest_count": 300, "cost_per_guest": 500, "number_of_meal_events": 1},
            ),
        ]
    )
    mock_llm.invoke.return_value = AIMessage(content="Here is your wedding budget plan.")

    at = AppTest.from_file(str(MAIN_PY))
    at.run(timeout=30)

    at.chat_input[0].set_value("I have 300 guests and a ₹10 lakh budget. Create a wedding budget.")
    at.run(timeout=30)

    assert not at.exception
    assert at.session_state.plan_state["budget"]["total_budget"] == 1_000_000
    assert at.session_state.plan_state["catering"]["total_cost"] == 150_000.0

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total budget"] == "₹1,000,000"

    # Recommendations tab should show the final response text.
    markdowns = " ".join(m.value for m in at.markdown)
    assert "Here is your wedding budget plan." in markdowns
