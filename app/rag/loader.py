"""Loads Markdown knowledge-base documents from disk.

Each document may start with simple `key: value` frontmatter delimited by
`---` lines (title, category, type). Frontmatter is optional — documents
without it fall back to their parent directory name as the category and their
filename as the title.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.rag.models import Document

logger = logging.getLogger(__name__)


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw_text

    metadata: dict[str, str] = {}
    end_index: int | None = None
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            end_index = index
            break
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()

    if end_index is None:
        return {}, raw_text

    body = "\n".join(lines[end_index + 1 :]).strip()
    return metadata, body


def load_documents(root_dir: Path) -> list[Document]:
    """Load every `.md` file under root_dir (recursively) into a Document."""
    documents: list[Document] = []

    for path in sorted(root_dir.rglob("*.md")):
        raw_text = path.read_text(encoding="utf-8")
        metadata, body = _parse_frontmatter(raw_text)

        documents.append(
            Document(
                content=body,
                source_path=path.relative_to(root_dir).as_posix(),
                category=metadata.get("category", path.parent.name),
                title=metadata.get("title", path.stem),
            )
        )

    logger.info("Loaded %d document(s) from %s", len(documents), root_dir)
    return documents
