"""Shared pytest fixtures for the Aegis test suite."""

from __future__ import annotations

from typing import Generator

import pytest

from aegis.config import reset_settings
from aegis.rag.embeddings import HashingEmbeddings
from aegis.rag.retriever import RAGKnowledgeBase, set_rag_knowledge_base
from aegis.rag.vector_store import InMemoryVectorStore, reset_vector_store
from aegis.services.runs import set_run_manager


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch) -> Generator[None, None, None]:
    """Every test gets fresh settings, an empty offline knowledge base and its own runs folder.

    The knowledge base uses HashingEmbeddings so no test downloads an embedding model, and
    AEGIS_RUNS_DIR points at a temp folder so tests never write into the repo's runs/.
    """
    monkeypatch.setenv("AEGIS_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("AEGIS_CORPUS_DIR", str(tmp_path / "no-corpus"))
    reset_settings(None)
    reset_vector_store()
    set_rag_knowledge_base(RAGKnowledgeBase(vector_store=InMemoryVectorStore(), embeddings=HashingEmbeddings()))
    set_run_manager(None)
    yield
    set_run_manager(None)
    set_rag_knowledge_base(None)
    reset_vector_store()
    reset_settings(None)
