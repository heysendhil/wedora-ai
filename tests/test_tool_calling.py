from unittest.mock import MagicMock, patch

import pytest
from google.genai.errors import APIError

from app.config.settings import Settings
from app.llm.tool_calling import ToolCallingLLMService, ToolCallingServiceError


@pytest.fixture
def settings() -> Settings:
    return Settings(google_api_key="test-key", google_model="gemini-2.0-flash")


def _function_call(name: str, args: object) -> MagicMock:
    call = MagicMock()
    call.name = name
    call.args = args
    return call


def _tool_call_response(function_calls: list[MagicMock]) -> MagicMock:
    response = MagicMock()
    response.text = None
    response.function_calls = function_calls
    response.candidates = [MagicMock(content=MagicMock(name="model_turn"))]
    return response


def _final_response(text: str) -> MagicMock:
    response = MagicMock()
    response.text = text
    response.function_calls = []
    return response


@patch("app.llm.tool_calling.genai.Client")
def test_run_executes_a_requested_tool_and_returns_the_final_answer(
    mock_client_cls: MagicMock, settings: Settings
) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = [
        _tool_call_response([_function_call("calculate_wedding_budget", {"total_budget": 1_000_000})]),
        _final_response("Here is your wedding budget breakdown."),
    ]

    service = ToolCallingLLMService(settings)
    result = service.run("I have 300 guests and ₹10 lakh. Create a wedding budget.")

    assert result.answer == "Here is your wedding budget breakdown."
    assert len(result.tool_calls) == 1
    entry = result.tool_calls[0]
    assert entry.tool_name == "calculate_wedding_budget"
    assert entry.succeeded is True
    assert entry.result["total_budget"] == 1_000_000

    second_call_contents = mock_client.models.generate_content.call_args_list[1].kwargs["contents"]
    tool_response_content = second_call_contents[-1]
    assert tool_response_content.role == "user"
    assert tool_response_content.parts[0].function_response.name == "calculate_wedding_budget"


@patch("app.llm.tool_calling.genai.Client")
def test_run_executes_multiple_tool_calls_in_a_single_round(mock_client_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = [
        _tool_call_response(
            [
                _function_call(
                    "calculate_catering_cost",
                    {"guest_count": 300, "cost_per_guest": 500, "number_of_meal_events": 1},
                ),
                _function_call("check_weather", {"location": "Chennai", "forecast_date": "2026-12-05"}),
            ]
        ),
        _final_response("Here's the catering cost and forecast."),
    ]

    service = ToolCallingLLMService(settings)
    result = service.run("How much will catering cost and what's the weather like?")

    assert len(result.tool_calls) == 2
    assert {entry.tool_name for entry in result.tool_calls} == {"calculate_catering_cost", "check_weather"}
    assert all(entry.succeeded for entry in result.tool_calls)


@patch("app.llm.tool_calling.genai.Client")
def test_run_returns_final_answer_immediately_when_no_tool_is_needed(
    mock_client_cls: MagicMock, settings: Settings
) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.return_value = _final_response("Congratulations on your wedding!")

    service = ToolCallingLLMService(settings)
    result = service.run("Congratulate me on my wedding.")

    assert result.answer == "Congratulations on your wedding!"
    assert result.tool_calls == []
    assert mock_client.models.generate_content.call_count == 1


@patch("app.llm.tool_calling.genai.Client")
def test_run_reports_invalid_tool_arguments_back_to_the_llm_instead_of_crashing(
    mock_client_cls: MagicMock, settings: Settings
) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = [
        _tool_call_response([_function_call("calculate_wedding_budget", {})]),  # missing total_budget
        _final_response("I need a total budget amount to proceed."),
    ]

    service = ToolCallingLLMService(settings)
    result = service.run("Create a wedding budget.")

    entry = result.tool_calls[0]
    assert entry.succeeded is False
    assert "total_budget" in entry.error

    second_call_contents = mock_client.models.generate_content.call_args_list[1].kwargs["contents"]
    payload = second_call_contents[-1].parts[0].function_response.response
    assert "error" in payload


@patch("app.llm.tool_calling.genai.Client")
def test_run_handles_unknown_tool_name_without_executing_anything(
    mock_client_cls: MagicMock, settings: Settings
) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = [
        _tool_call_response([_function_call("delete_all_wedding_data", {})]),
        _final_response("I can't do that, but here's what I can help with."),
    ]

    service = ToolCallingLLMService(settings)
    result = service.run("Delete all wedding data.")

    entry = result.tool_calls[0]
    assert entry.succeeded is False
    assert "Unknown tool" in entry.error


@patch("app.llm.tool_calling.genai.Client")
def test_run_handles_non_object_arguments(mock_client_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = [
        _tool_call_response([_function_call("calculate_wedding_budget", "not an object")]),
        _final_response("Let's try again."),
    ]

    service = ToolCallingLLMService(settings)
    result = service.run("Create a wedding budget.")

    entry = result.tool_calls[0]
    assert entry.succeeded is False
    assert "must be an object" in entry.error


@patch("app.llm.tool_calling.genai.Client")
def test_run_raises_after_exceeding_max_tool_call_rounds(mock_client_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_client_cls.return_value
    endless_tool_call = _tool_call_response(
        [_function_call("check_weather", {"location": "Chennai", "forecast_date": "2026-12-05"})]
    )
    mock_client.models.generate_content.side_effect = [endless_tool_call, endless_tool_call, endless_tool_call]

    service = ToolCallingLLMService(settings, max_tool_call_rounds=3)

    with pytest.raises(ToolCallingServiceError, match="maximum tool-call rounds"):
        service.run("Keep checking the weather forever.")


@patch("app.llm.tool_calling.genai.Client")
def test_run_wraps_gemini_errors(mock_client_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = APIError(500, {"error": {"message": "boom"}})

    service = ToolCallingLLMService(settings)

    with pytest.raises(ToolCallingServiceError):
        service.run("Create a wedding budget.")
