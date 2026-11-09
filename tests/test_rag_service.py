from unittest.mock import MagicMock

from app.rag.models import RetrievedChunk
from app.rag.rag_service import NO_CONTEXT_ANSWER, RAGService


def _chunk(source_path: str, title: str, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        content=content,
        source_path=source_path,
        category="tamil_wedding",
        title=title,
        chunk_index=0,
        distance=0.1,
    )


def test_answer_returns_fallback_when_nothing_is_retrieved() -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = []
    llm_service = MagicMock()

    service = RAGService(retriever, llm_service)
    result = service.answer("Some question")

    assert result.answer == NO_CONTEXT_ANSWER
    assert result.sources == []
    llm_service.get_response.assert_not_called()


def test_answer_passes_retrieved_context_to_the_llm_and_returns_sources() -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        _chunk("tamil_wedding/tamil_wedding_day_rituals.md", "Tamil Wedding Day Rituals", "Oonjal ceremony details."),
        _chunk("tamil_wedding/tamil_wedding_pre_wedding_rituals.md", "Pre-Wedding Rituals", "Nalangu details."),
    ]
    llm_service = MagicMock()
    llm_service.get_response.return_value = "Traditional Tamil weddings include Oonjal and Nalangu. [Source 1][Source 2]"

    service = RAGService(retriever, llm_service, top_k=2)
    result = service.answer("What ceremonies are in a Tamil wedding?")

    retriever.retrieve.assert_called_once_with("What ceremonies are in a Tamil wedding?", top_k=2)

    messages = llm_service.get_response.call_args[0][0]
    assert messages[0]["role"] == "system"
    assert "Oonjal ceremony details." in messages[1]["content"]
    assert "Nalangu details." in messages[1]["content"]

    assert result.answer == llm_service.get_response.return_value
    assert [s.source_path for s in result.sources] == [
        "tamil_wedding/tamil_wedding_day_rituals.md",
        "tamil_wedding/tamil_wedding_pre_wedding_rituals.md",
    ]


def test_answer_deduplicates_sources_from_the_same_document() -> None:
    retriever = MagicMock()
    retriever.retrieve.return_value = [
        _chunk("tamil_wedding/tamil_wedding_day_rituals.md", "Tamil Wedding Day Rituals", "Chunk A"),
        _chunk("tamil_wedding/tamil_wedding_day_rituals.md", "Tamil Wedding Day Rituals", "Chunk B"),
    ]
    llm_service = MagicMock()
    llm_service.get_response.return_value = "An answer."

    service = RAGService(retriever, llm_service)
    result = service.answer("A question")

    assert len(result.sources) == 1
    assert result.sources[0].source_path == "tamil_wedding/tamil_wedding_day_rituals.md"
