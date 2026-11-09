"""FastAPI app entry point: `uvicorn app.api.server:app --reload --port 8000`.

Builds the same Settings -> VectorStore -> Retriever -> WedoraPlanningGraph
stack the Streamlit app builds (see main.py:_build_graph), once at startup,
and exposes it over HTTP for the Next.js frontend in frontend/.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.api.store import ConversationStore
from app.config.settings import load_settings
from app.graph.wedora_graph import WedoraPlanningGraph
from app.rag.embeddings import EmbeddingService
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_FRONTEND_ORIGIN = "http://localhost:3000"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Setting up Wedora...")
    settings = load_settings()
    persist_dir = PROJECT_ROOT / settings.chroma_persist_dir
    vector_store = VectorStore(persist_dir=persist_dir, collection_name=settings.chroma_collection_name)
    retriever = Retriever(EmbeddingService(settings), vector_store)

    app.state.graph = WedoraPlanningGraph(settings, retriever)
    app.state.conversation_store = ConversationStore()
    logger.info("Wedora ready.")
    yield


app = FastAPI(title="Wedora API", lifespan=lifespan)

frontend_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGIN", DEFAULT_FRONTEND_ORIGIN).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=frontend_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
