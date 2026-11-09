"""HTTP routes for the Wedora API: conversation CRUD + a streaming chat endpoint.

Thin wrapper only — all planning logic still lives in WedoraPlanningGraph
(app/graph/) and the RAG stack (app/rag/); nothing here reimplements them.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import ChatRequest, ConversationDetail, ConversationSummary, HealthResponse, MessageOut
from app.api.store import Conversation, ConversationStore, Message
from app.common.errors import sanitize_error_message
from app.graph.wedora_graph import WedoraPlanningGraph
from app.ui.plan_state import extract_latest_tool_results

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

# Words per SSE "token" frame and the pacing between frames — purely a
# client-side typing effect: the graph has already finished running by the
# time this chunking starts (see the comment on stream_message below).
_CHUNK_WORD_COUNT = 4
_CHUNK_DELAY_SECONDS = 0.03


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _get_store(request: Request) -> ConversationStore:
    return request.app.state.conversation_store


def _get_graph(request: Request) -> WedoraPlanningGraph:
    return request.app.state.graph


def _to_summary(conversation: Conversation) -> ConversationSummary:
    return ConversationSummary(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


def _require_conversation(store: ConversationStore, conversation_id: str) -> Conversation:
    conversation = store.get(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", google_connected=hasattr(request.app.state, "graph"))


@router.post("/conversations", response_model=ConversationSummary)
def create_conversation(request: Request) -> ConversationSummary:
    conversation = _get_store(request).create()
    return _to_summary(conversation)


@router.get("/conversations", response_model=list[ConversationSummary])
def list_conversations(request: Request) -> list[ConversationSummary]:
    return [_to_summary(c) for c in _get_store(request).list()]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str, request: Request) -> ConversationDetail:
    conversation = _require_conversation(_get_store(request), conversation_id)
    return ConversationDetail(
        **_to_summary(conversation).model_dump(),
        messages=[MessageOut(role=m.role, content=m.content, created_at=m.created_at) for m in conversation.messages],
        plan_state=conversation.plan_state,
        budget_status=conversation.budget_status,
        retrieved_knowledge=conversation.retrieved_knowledge,
    )


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, request: Request) -> None:
    if not _get_store(request).delete(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")


@router.post("/conversations/{conversation_id}/messages")
async def stream_message(conversation_id: str, chat_request: ChatRequest, request: Request) -> StreamingResponse:
    store = _get_store(request)
    conversation = _require_conversation(store, conversation_id)
    graph = _get_graph(request)

    return StreamingResponse(
        _run_and_stream(conversation, chat_request.message, graph),
        media_type="text/event-stream",
    )


async def _run_and_stream(conversation: Conversation, user_message: str, graph: WedoraPlanningGraph) -> AsyncIterator[str]:
    async with conversation.lock:
        conversation.messages.append(Message(role="user", content=user_message))
        conversation.maybe_set_title(user_message)
        conversation.touch()

        try:
            # WedoraPlanningGraph.run() is a blocking call (LLM + RAG + tool
            # calls); run it off the event loop rather than streaming tokens
            # from inside the graph (which would require changing the graph's
            # LLM calls — out of scope here). The typing effect below is a
            # client-facing chunking of the already-finished response.
            result = await asyncio.to_thread(graph.run, user_message, memory=conversation.memory)
        except Exception as exc:  # noqa: BLE001 - surface any failure to the client rather than crashing
            logger.exception("Wedora planning graph failed")
            conversation.messages.pop()  # don't keep a user message that got no answer
            yield _sse("error", {"message": sanitize_error_message(str(exc))})
            return

        # Persist before streaming the (interruptible) typing effect below: the
        # graph has already fully run at this point, so a client disconnecting
        # mid-stream (tab close, navigation, flaky network) must not discard
        # the result — only the cosmetic chunked delivery should be at risk.
        answer = result.final_response
        conversation.plan_state.update(extract_latest_tool_results(result.tool_call_log))
        conversation.budget_status = result.budget_status
        conversation.retrieved_knowledge = result.retrieved_knowledge
        conversation.messages.append(Message(role="assistant", content=answer))
        conversation.touch()

        words = answer.split(" ")
        for i in range(0, len(words), _CHUNK_WORD_COUNT):
            chunk = " ".join(words[i : i + _CHUNK_WORD_COUNT])
            if i + _CHUNK_WORD_COUNT < len(words):
                chunk += " "
            yield _sse("token", {"text": chunk})
            await asyncio.sleep(_CHUNK_DELAY_SECONDS)

        yield _sse(
            "done",
            {
                "message": answer,
                "plan_state": conversation.plan_state,
                "budget_status": result.budget_status,
                "node_log": result.node_log,
                "retrieved_knowledge": result.retrieved_knowledge,
            },
        )
