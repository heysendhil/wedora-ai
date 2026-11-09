from pathlib import Path

from app.rag.models import Chunk
from app.rag.vector_store import VectorStore


def _make_chunk(chunk_id: str, content: str, source_path: str = "venues/sample.md") -> Chunk:
    return Chunk(
        id=chunk_id,
        content=content,
        source_path=source_path,
        category="venues",
        title="Sample",
        chunk_index=0,
    )


def test_query_returns_empty_list_when_store_is_empty(tmp_path: Path) -> None:
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="empty_collection")

    results = store.query(query_embedding=[1.0, 0.0], top_k=3)

    assert results == []


def test_add_and_query_returns_the_closest_chunk(tmp_path: Path) -> None:
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_collection")

    venue_chunk = _make_chunk("a", "Content about venues", source_path="venues/sample.md")
    catering_chunk = _make_chunk("b", "Content about catering", source_path="catering/sample.md")

    store.add_chunks([venue_chunk, catering_chunk], embeddings=[[1.0, 0.0], [0.0, 1.0]])

    results = store.query(query_embedding=[0.9, 0.1], top_k=1)

    assert len(results) == 1
    assert results[0].source_path == "venues/sample.md"
    assert results[0].content == "Content about venues"
    assert results[0].category == "venues"


def test_count_reflects_number_of_stored_chunks(tmp_path: Path) -> None:
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_collection")
    assert store.count() == 0

    store.add_chunks([_make_chunk("a", "Some content")], embeddings=[[1.0, 0.0]])

    assert store.count() == 1


def test_add_chunks_upserts_by_id(tmp_path: Path) -> None:
    store = VectorStore(persist_dir=tmp_path / "chroma", collection_name="test_collection")

    store.add_chunks([_make_chunk("a", "Original content")], embeddings=[[1.0, 0.0]])
    store.add_chunks([_make_chunk("a", "Updated content")], embeddings=[[1.0, 0.0]])

    assert store.count() == 1
    results = store.query(query_embedding=[1.0, 0.0], top_k=1)
    assert results[0].content == "Updated content"
