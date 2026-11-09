"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

DEFAULT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_CHROMA_PERSIST_DIR = "data/chroma_db"
DEFAULT_CHROMA_COLLECTION_NAME = "wedora_knowledge"
DEFAULT_KNOWLEDGE_BASE_DIR = "data/knowledge"


@dataclass(frozen=True)
class Settings:
    # repr=False: dataclasses print every field's value in __repr__/__str__ by
    # default, which would leak the real key into any accidental print(settings),
    # logger call, or st.write(settings). Excluding it here means the key can
    # never leak that way, even if someone stringifies the whole object later.
    google_api_key: str = field(repr=False)
    google_model: str
    google_embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chroma_persist_dir: str = DEFAULT_CHROMA_PERSIST_DIR
    chroma_collection_name: str = DEFAULT_CHROMA_COLLECTION_NAME
    knowledge_base_dir: str = DEFAULT_KNOWLEDGE_BASE_DIR


def load_settings() -> Settings:
    """Load and validate settings from the environment (and .env, if present)."""
    load_dotenv()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your Gemini API key "
            "(from https://aistudio.google.com/apikey)."
        )

    return Settings(
        google_api_key=api_key,
        google_model=os.getenv("GOOGLE_MODEL", DEFAULT_MODEL),
        google_embedding_model=os.getenv("GOOGLE_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", DEFAULT_CHROMA_PERSIST_DIR),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_CHROMA_COLLECTION_NAME),
        knowledge_base_dir=os.getenv("KNOWLEDGE_BASE_DIR", DEFAULT_KNOWLEDGE_BASE_DIR),
    )
