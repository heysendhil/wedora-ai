from unittest.mock import MagicMock, patch

import pytest
from google.genai.errors import APIError

from app.config.settings import Settings
from app.llm.service import LLMService, LLMServiceError


@pytest.fixture
def settings() -> Settings:
    return Settings(google_api_key="test-key", google_model="gemini-2.0-flash")


def _mock_response(text: str | None) -> MagicMock:
    response = MagicMock()
    response.text = text
    return response


@patch("app.llm.service.genai.Client")
def test_get_response_returns_reply_text(mock_client_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.return_value = _mock_response("Congrats on your wedding!")

    service = LLMService(settings)
    result = service.get_response([{"role": "user", "content": "Plan my wedding"}])

    assert result == "Congrats on your wedding!"
    _, kwargs = mock_client.models.generate_content.call_args
    assert kwargs["model"] == "gemini-2.0-flash"
    assert [part.text for content in kwargs["contents"] for part in content.parts] == ["Plan my wedding"]


@patch("app.llm.service.genai.Client")
def test_get_response_handles_empty_content(mock_client_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.return_value = _mock_response(None)

    service = LLMService(settings)
    result = service.get_response([{"role": "user", "content": "Hi"}])

    assert result == ""


@patch("app.llm.service.genai.Client")
def test_get_response_wraps_gemini_errors(mock_client_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_client_cls.return_value
    mock_client.models.generate_content.side_effect = APIError(500, {"error": {"message": "boom"}})

    service = LLMService(settings)

    with pytest.raises(LLMServiceError):
        service.get_response([{"role": "user", "content": "Hi"}])
