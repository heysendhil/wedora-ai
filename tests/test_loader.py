from pathlib import Path

from app.rag.loader import load_documents


def test_load_documents_parses_frontmatter_and_strips_it_from_content(tmp_path: Path) -> None:
    category_dir = tmp_path / "venues"
    category_dir.mkdir()
    (category_dir / "sample.md").write_text(
        "---\n"
        "title: Sample Venue Doc\n"
        "category: venues\n"
        "type: sample_knowledge\n"
        "---\n"
        "\n"
        "# Heading\n\nSome body text.\n"
    )

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    doc = documents[0]
    assert doc.title == "Sample Venue Doc"
    assert doc.category == "venues"
    assert doc.source_path == "venues/sample.md"
    assert "Some body text." in doc.content
    assert "title: Sample Venue Doc" not in doc.content


def test_load_documents_falls_back_when_frontmatter_is_missing(tmp_path: Path) -> None:
    category_dir = tmp_path / "catering"
    category_dir.mkdir()
    (category_dir / "no_frontmatter.md").write_text("Just plain content.")

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    doc = documents[0]
    assert doc.category == "catering"
    assert doc.title == "no_frontmatter"
    assert doc.content == "Just plain content."


def test_load_documents_returns_empty_list_when_no_markdown_files(tmp_path: Path) -> None:
    assert load_documents(tmp_path) == []


def test_load_documents_recurses_into_multiple_categories(tmp_path: Path) -> None:
    for category in ("venues", "catering"):
        category_dir = tmp_path / category
        category_dir.mkdir()
        (category_dir / "doc.md").write_text(f"Content for {category}.")

    documents = load_documents(tmp_path)

    categories = {doc.category for doc in documents}
    assert categories == {"venues", "catering"}
