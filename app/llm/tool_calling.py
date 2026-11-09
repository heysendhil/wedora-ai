"""LLM tool-calling orchestration.

Lets the LLM decide when a wedding-planning tool is needed, executes requested
tools safely via app/tools/registry.py, feeds results back to the LLM, and
returns its final response. This is a plain request/response loop — no
LangGraph, no autonomous agent framework — the LLM only ever picks from the
fixed set of tools declared in TOOL_SCHEMAS.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.config.settings import Settings
from app.llm.message_adapter import to_gemini_contents
from app.tools.errors import ToolExecutionError, ToolInputError
from app.tools.registry import execute_tool
from app.tools.schemas import TOOL_SCHEMAS

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOOL_CALL_ROUNDS = 5

SYSTEM_PROMPT = (
    "You are Wedora, an intelligent wedding planning assistant. You have tools "
    "available for budget allocation, catering cost, venue capacity, wedding "
    "scheduling, shopping lists, venue comparison, travel cost, and weather "
    "forecasts. Call a tool whenever the user's request needs a calculation or "
    "structured lookup one of these tools provides, instead of estimating it "
    "yourself. You may call multiple tools, including the same tool more than "
    "once, before answering. Once you have what you need, give a clear final "
    "answer that uses the tool results."
)


class ToolCallingServiceError(Exception):
    """Raised when the tool-calling LLM flow fails unrecoverably."""


@dataclass(frozen=True)
class ToolExecutionLogEntry:
    """A record of one tool the LLM requested and what happened when it ran."""

    tool_name: str
    arguments: dict
    result: dict | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class ToolCallingResult:
    answer: str
    tool_calls: list[ToolExecutionLogEntry] = field(default_factory=list)


def _to_gemini_tools() -> list[types.Tool]:
    """Convert TOOL_SCHEMAS (OpenAI tool-calling shape) into Gemini function
    declarations. The `parameters` JSON schema content is reused as-is —
    Gemini's FunctionDeclaration accepts a plain JSON Schema dict directly via
    `parameters_json_schema`, so no schema rewriting is needed, only reshaping.
    """
    declarations = [
        types.FunctionDeclaration(
            name=schema["function"]["name"],
            description=schema["function"]["description"],
            parameters_json_schema=schema["function"]["parameters"],
        )
        for schema in TOOL_SCHEMAS
    ]
    return [types.Tool(function_declarations=declarations)]


class ToolCallingLLMService:
    """Runs the LLM tool-calling loop: decide -> validate -> execute -> respond."""

    def __init__(self, settings: Settings, max_tool_call_rounds: int = DEFAULT_MAX_TOOL_CALL_ROUNDS) -> None:
        self._model = settings.google_model
        self._client = genai.Client(api_key=settings.google_api_key)
        self._max_tool_call_rounds = max_tool_call_rounds
        self._tools = _to_gemini_tools()

    def run(self, user_message: str, conversation_history: list[dict] | None = None) -> ToolCallingResult:
        history = (conversation_history or []) + [{"role": "user", "content": user_message}]
        system_instruction, contents = to_gemini_contents(history)

        executed_tools: list[ToolExecutionLogEntry] = []

        for round_index in range(self._max_tool_call_rounds):
            response = self._request_completion(contents, system_instruction)
            function_calls = response.function_calls or []

            if not function_calls:
                logger.info("LLM produced a final answer after %d tool-call round(s)", round_index)
                return ToolCallingResult(answer=response.text or "", tool_calls=executed_tools)

            logger.info(
                "LLM selected %d tool call(s) in round %d: %s",
                len(function_calls),
                round_index,
                [call.name for call in function_calls],
            )

            # The model's own turn (its function-call request) must be part of
            # history before the corresponding tool responses that answer it.
            contents.append(response.candidates[0].content)

            response_parts: list[types.Part] = []
            for call in function_calls:
                log_entry = self._execute_tool_call(call)
                executed_tools.append(log_entry)
                payload = log_entry.result if log_entry.succeeded else {"error": log_entry.error}
                response_parts.append(
                    types.Part(function_response=types.FunctionResponse(name=call.name, response=payload))
                )
            contents.append(types.Content(role="user", parts=response_parts))

        logger.warning("Reached max tool-call rounds (%d) without a final answer", self._max_tool_call_rounds)
        raise ToolCallingServiceError(
            f"Exceeded maximum tool-call rounds ({self._max_tool_call_rounds}) without a final answer"
        )

    def _request_completion(self, contents: list[types.Content], system_instruction: str | None):
        try:
            return self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=self._tools,
                    # We dispatch tools ourselves through the validated registry
                    # below — never let the SDK execute a Python callable for us.
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                ),
            )
        except APIError as exc:
            logger.error("Gemini API call failed: %s", exc)
            raise ToolCallingServiceError(f"LLM request failed: {exc}") from exc

    def _execute_tool_call(self, call: types.FunctionCall) -> ToolExecutionLogEntry:
        tool_name = call.name or ""
        arguments = call.args or {}

        if not isinstance(arguments, dict):
            error_message = f"{tool_name}: arguments must be an object"
            logger.warning(error_message)
            return ToolExecutionLogEntry(tool_name=tool_name, arguments={}, error=error_message)

        logger.info("Executing tool '%s' with arguments: %s", tool_name, arguments)

        try:
            result = execute_tool(tool_name, arguments)
        except (ToolInputError, ToolExecutionError) as exc:
            logger.warning("Tool '%s' failed: %s", tool_name, exc)
            return ToolExecutionLogEntry(tool_name=tool_name, arguments=arguments, error=str(exc))

        logger.info("Tool '%s' executed successfully", tool_name)
        return ToolExecutionLogEntry(tool_name=tool_name, arguments=arguments, result=result)
