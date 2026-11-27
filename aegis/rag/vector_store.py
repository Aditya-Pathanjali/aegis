"""In-memory vector store for the reference documents.

The corpus is a handful of Markdown files, so cosine similarity over a NumPy matrix is exact,
instant and needs no database. It is rebuilt from `corpus/` every time the app starts.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

from aegis.rag.chunker import DocumentChunk


class VectorSearchResult(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class BaseVectorStore(ABC):
    """Abstract Vector Store interface."""

    @abstractmethod
    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
        pass

    @abstractmethod
    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        """Retrieves a single chunk by its ID."""
        pass

    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 5, min_score: float = 0.0) -> List[VectorSearchResult]:
        pass

    @abstractmethod
    def list_documents(self) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def clear(self) -> None:
        pass


class InMemoryVectorStore(BaseVectorStore):
    """Exact cosine search over normalised embeddings held in memory. Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: Dict[str, DocumentChunk] = {}
        self._order: List[str] = []
        self._matrix: Optional[np.ndarray] = None
        self._rows: List[np.ndarray] = []

    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self._lock:
            for chunk, emb in zip(chunks, embeddings):
                vec = np.asarray(emb, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
                if chunk.chunk_id in self._chunks:
                    # Re-ingesting the same chunk replaces it instead of duplicating it.
                    self._rows[self._order.index(chunk.chunk_id)] = vec
                else:
                    self._order.append(chunk.chunk_id)
                    self._rows.append(vec)
                self._chunks[chunk.chunk_id] = chunk
            self._matrix = np.vstack(self._rows) if self._rows else None

    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        return self._chunks.get(chunk_id)

    def search(self, query_embedding: List[float], top_k: int = 5, min_score: float = 0.0) -> List[VectorSearchResult]:
        with self._lock:
            if self._matrix is None or top_k <= 0:
                return []
            query = np.asarray(query_embedding, dtype=np.float32)
            norm = float(np.linalg.norm(query))
            if norm == 0:
                return []
            scores = self._matrix @ (query / norm)
            best = np.argsort(-scores)[:top_k]
            results: List[VectorSearchResult] = []
            for idx in best:
                score = float(scores[idx])
                if score < min_score:
                    continue
                chunk = self._chunks[self._order[idx]]
                results.append(
                    VectorSearchResult(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        text=chunk.text,
                        score=round(score, 4),
                        metadata=dict(chunk.metadata),
                    )
                )
            return results

    def list_documents(self) -> List[Dict[str, Any]]:
        docs: Dict[str, Dict[str, Any]] = {}
        for chunk_id in self._order:
            chunk = self._chunks[chunk_id]
            entry = docs.setdefault(
                chunk.doc_id,
                {
                    "doc_id": chunk.doc_id,
                    "title": chunk.metadata.get("title", chunk.doc_id),
                    "source": chunk.metadata.get("source", ""),
                    "chunk_count": 0,
                },
            )
            entry["chunk_count"] += 1
        return list(docs.values())

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._order.clear()
            self._rows.clear()
            self._matrix = None


_global_vector_store: Optional[InMemoryVectorStore] = None


def get_vector_store() -> InMemoryVectorStore:
    global _global_vector_store
    if _global_vector_store is None:
        _global_vector_store = InMemoryVectorStore()
    return _global_vector_store


def reset_vector_store() -> None:
    global _global_vector_store
    _global_vector_store = None
