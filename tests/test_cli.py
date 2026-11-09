from unittest.mock import MagicMock, patch

import pytest

from app.llm.service import LLMServiceError
from cli import run_chat


def test_run_chat_exits_cleanly_on_exit_command(capsys: pytest.CaptureFixture) -> None:
    service = MagicMock()

    with patch_input(["exit"]):
        run_chat(service)

    service.get_response.assert_not_called()
    assert "Goodbye!" in capsys.readouterr().out


def test_run_chat_exits_cleanly_on_eof(capsys: pytest.CaptureFixture) -> None:
    service = MagicMock()

    with patch_input(EOFError()):
        run_chat(service)

    assert "Goodbye!" in capsys.readouterr().out


def test_run_chat_ignores_blank_input_and_keeps_going(capsys: pytest.CaptureFixture) -> None:
    service = MagicMock()
    service.get_response.return_value = "Sure, tell me more."

    with patch_input(["", "  ", "Plan my wedding", "exit"]):
        run_chat(service)

    service.get_response.assert_called_once()
    assert "Sure, tell me more." in capsys.readouterr().out


def test_run_chat_prints_answer_and_keeps_history(capsys: pytest.CaptureFixture) -> None:
    service = MagicMock()
    service.get_response.return_value = "Here is some advice."

    with patch_input(["What ceremonies should I include?", "exit"]):
        run_chat(service)

    # call_args holds a reference to the same history list run_chat keeps mutating,
    # so by now it also has the assistant's reply appended after the call was made.
    messages = service.get_response.call_args[0][0]
    assert messages[0]["role"] == "system"
    assert messages[-2] == {"role": "user", "content": "What ceremonies should I include?"}
    assert messages[-1] == {"role": "assistant", "content": "Here is some advice."}
    assert "Here is some advice." in capsys.readouterr().out


def test_run_chat_handles_llm_service_error_without_crashing(capsys: pytest.CaptureFixture) -> None:
    service = MagicMock()
    service.get_response.side_effect = LLMServiceError("provider unavailable")

    with patch_input(["Plan my wedding", "exit"]):
        run_chat(service)

    output = capsys.readouterr().out
    assert "something went wrong" in output
    assert "Goodbye!" in output


def patch_input(values):
    """Feed a sequence of input() return values, or raise if given an exception instance."""
    if isinstance(values, BaseException):
        return patch("builtins.input", side_effect=values)
    return patch("builtins.input", side_effect=list(values))
