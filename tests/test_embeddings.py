from unittest.mock import MagicMock, patch

import pytest
from google.genai.errors import APIError

from app.config.settings import Settings
from app.rag.embeddings import EmbeddingService, EmbeddingServiceError


@pytest.fixture
def settings() -> Settings:
    return Settings(
        google_api_key="test-key", google_model="gemini-2.0-flash", google_embedding_model="models/text-embedding-004"
    )


@patch("app.rag.embeddings.GoogleGenerativeAIEmbeddings")
def test_embed_texts_returns_vectors_in_order(mock_embeddings_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_embeddings_cls.return_value
    mock_client.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]

    service = EmbeddingService(settings)
    result = service.embed_texts(["first", "second"])

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    mock_client.embed_documents.assert_called_once_with(["first", "second"])


@patch("app.rag.embeddings.GoogleGenerativeAIEmbeddings")
def test_embed_texts_returns_empty_list_without_calling_the_api(mock_embeddings_cls: MagicMock, settings: Settings) -> None:
    service = EmbeddingService(settings)

    result = service.embed_texts([])

    assert result == []
    mock_embeddings_cls.return_value.embed_documents.assert_not_called()


@patch("app.rag.embeddings.GoogleGenerativeAIEmbeddings")
def test_embed_query_embeds_a_single_string_and_returns_its_vector(
    mock_embeddings_cls: MagicMock, settings: Settings
) -> None:
    mock_client = mock_embeddings_cls.return_value
    mock_client.embed_documents.return_value = [[0.5, 0.6]]

    service = EmbeddingService(settings)
    result = service.embed_query("a query")

    assert result == [0.5, 0.6]
    mock_client.embed_documents.assert_called_once_with(["a query"])


@patch("app.rag.embeddings.GoogleGenerativeAIEmbeddings")
def test_embed_texts_wraps_gemini_errors(mock_embeddings_cls: MagicMock, settings: Settings) -> None:
    mock_client = mock_embeddings_cls.return_value
    mock_client.embed_documents.side_effect = APIError(500, {"error": {"message": "boom"}})

    service = EmbeddingService(settings)

    with pytest.raises(EmbeddingServiceError):
        service.embed_texts(["text"])
