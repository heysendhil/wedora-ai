from unittest.mock import MagicMock

from app.rag.models import RetrievedChunk
from app.rag.retriever import Retriever


def test_retrieve_embeds_the_question_and_queries_the_vector_store() -> None:
    embedding_service = MagicMock()
    embedding_service.embed_query.return_value = [0.1, 0.2, 0.3]

    expected_chunk = RetrievedChunk(
        content="Some content",
        source_path="venues/sample.md",
        category="venues",
        title="Sample",
        chunk_index=0,
        distance=0.05,
    )
    vector_store = MagicMock()
    vector_store.query.return_value = [expected_chunk]

    retriever = Retriever(embedding_service, vector_store)
    results = retriever.retrieve("What venues are good?", top_k=3)

    embedding_service.embed_query.assert_called_once_with("What venues are good?")
    vector_store.query.assert_called_once_with([0.1, 0.2, 0.3], top_k=3)
    assert results == [expected_chunk]


def test_retrieve_uses_default_top_k_when_not_specified() -> None:
    embedding_service = MagicMock()
    embedding_service.embed_query.return_value = [0.1]
    vector_store = MagicMock()
    vector_store.query.return_value = []

    retriever = Retriever(embedding_service, vector_store)
    retriever.retrieve("Any question")

    _, kwargs = vector_store.query.call_args
    assert kwargs["top_k"] == 4


def test_retrieve_returns_empty_list_when_vector_store_has_no_matches() -> None:
    embedding_service = MagicMock()
    embedding_service.embed_query.return_value = [0.1]
    vector_store = MagicMock()
    vector_store.query.return_value = []

    retriever = Retriever(embedding_service, vector_store)
    results = retriever.retrieve("Any question")

    assert results == []
