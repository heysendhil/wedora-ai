from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.api.routes import router
from app.api.store import ConversationStore
from app.config.settings import Settings
from app.graph.state import RequirementAnalysis
from app.graph.wedora_graph import WedoraPlanningGraph


@pytest.fixture
def settings() -> Settings:
    return Settings(google_api_key="test-key", google_model="gemini-2.0-flash")


@pytest.fixture
def client(settings: Settings) -> TestClient:
    """A test app wired to a WedoraPlanningGraph with a mocked LLM and retriever —
    mirrors the mocking pattern in tests/test_wedora_graph.py, avoiding any real
    Google API call or Chroma vector store.
    """
    retriever = MagicMock()
    retriever.retrieve.return_value = []

    with patch("app.graph.nodes.ChatGoogleGenerativeAI") as mock_chat_llm:
        mock_llm = mock_chat_llm.return_value
        mock_llm.with_structured_output.return_value.invoke.return_value = RequirementAnalysis(
            needs_rag=False, needs_tools=False
        )
        mock_llm.invoke.return_value = AIMessage(content="Here is your wedding plan.")

        graph = WedoraPlanningGraph(settings, retriever)

        app = FastAPI()
        app.include_router(router)
        app.state.graph = graph
        app.state.conversation_store = ConversationStore()

        with TestClient(app) as test_client:
            yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "google_connected": True}


def test_create_list_get_delete_conversation(client: TestClient) -> None:
    created = client.post("/api/conversations").json()
    assert created["title"] == "New conversation"

    listed = client.get("/api/conversations").json()
    assert [c["id"] for c in listed] == [created["id"]]

    detail = client.get(f"/api/conversations/{created['id']}").json()
    assert detail["messages"] == []
    assert detail["plan_state"] == {}
    assert detail["budget_status"] == "not_applicable"
    assert detail["retrieved_knowledge"] == []

    delete_response = client.delete(f"/api/conversations/{created['id']}")
    assert delete_response.status_code == 204
    assert client.get(f"/api/conversations/{created['id']}").status_code == 404


def test_get_missing_conversation_404(client: TestClient) -> None:
    assert client.get("/api/conversations/does-not-exist").status_code == 404


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = block.splitlines()
        event = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
        data = next(line.removeprefix("data: ") for line in lines if line.startswith("data: "))
        import json

        events.append((event, json.loads(data)))
    return events


def test_send_message_streams_tokens_then_done(client: TestClient) -> None:
    conversation_id = client.post("/api/conversations").json()["id"]

    response = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"message": "What should our ceremony schedule look like?"},
    )
    assert response.status_code == 200

    events = _parse_sse(response.text)
    assert [event for event, _ in events[:-1]] == ["token"] * (len(events) - 1)
    assert events[-1][0] == "done"
    assert events[-1][1]["message"] == "Here is your wedding plan."

    streamed_text = "".join(data["text"] for event, data in events if event == "token")
    assert streamed_text == "Here is your wedding plan."

    detail = client.get(f"/api/conversations/{conversation_id}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["title"] == "What should our ceremony schedule look like?"


def test_send_message_to_missing_conversation_404(client: TestClient) -> None:
    response = client.post("/api/conversations/does-not-exist/messages", json={"message": "hi"})
    assert response.status_code == 404
