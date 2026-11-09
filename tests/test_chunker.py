from app.rag.chunker import chunk_documents, chunk_text
from app.rag.models import Document


def test_chunk_text_keeps_short_text_as_a_single_chunk() -> None:
    text = "Short paragraph one.\n\nShort paragraph two."

    chunks = chunk_text(text, chunk_size=800, chunk_overlap=100)

    assert len(chunks) == 1
    assert "Short paragraph one." in chunks[0]
    assert "Short paragraph two." in chunks[0]


def test_chunk_text_splits_long_text_into_multiple_chunks() -> None:
    paragraphs = [f"Paragraph {i}: " + ("word " * 30) for i in range(10)]
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)


def test_chunk_text_carries_overlap_into_the_next_chunk() -> None:
    paragraphs = [f"Paragraph {i}: " + ("word " * 30) for i in range(5)]
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)

    assert len(chunks) > 1
    tail_of_first = chunks[0][-20:]
    assert tail_of_first in chunks[1]


def test_chunk_documents_produces_chunks_with_source_metadata() -> None:
    document = Document(
        content="Paragraph one.\n\nParagraph two.",
        source_path="venues/sample.md",
        category="venues",
        title="Sample",
    )

    chunks = chunk_documents([document], chunk_size=800, chunk_overlap=50)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.id == "venues/sample.md::chunk_0"
    assert chunk.source_path == "venues/sample.md"
    assert chunk.category == "venues"
    assert chunk.title == "Sample"
    assert chunk.chunk_index == 0
