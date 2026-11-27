"""RAG Knowledge Base Retriever with source attribution."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, Field

from aegis.rag.chunker import DocumentChunker
from aegis.rag.embeddings import BaseEmbeddings, SentenceTransformerEmbeddings
from aegis.rag.vector_store import BaseVectorStore, VectorSearchResult, get_vector_store

_WORD = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "the", "and", "for", "with", "what", "which", "that", "this", "from", "does", "how",
    "are", "was", "were", "when", "why", "into", "about", "each", "should", "there",
}


def _words(text: str) -> Set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 3 and w not in _STOPWORDS}


def _is_identifier(word: str) -> bool:
    """Column names and engine symbols such as sensor_11, ps30, t24 or fd001."""
    return any(ch.isdigit() for ch in word) or "_" in word


def lexical_boost(query: str, text: str) -> float:
    """Extra score for exact word matches. Embeddings blur identifiers like sensor_11 and
    sensor_12 together, so an exact identifier match counts much more than a shared word."""
    shared = _words(query) & _words(text)
    return sum(0.3 if _is_identifier(w) else 0.03 for w in shared)


class RetrievedEvidence(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    source: str
    content: str
    relevance_score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RAGKnowledgeBase:
    """Orchestrates indexing, embedding, and evidence retrieval."""

    def __init__(
        self,
        vector_store: Optional[BaseVectorStore] = None,
        embeddings: Optional[BaseEmbeddings] = None,
        chunker: Optional[DocumentChunker] = None,
    ):
        self.vector_store = vector_store or get_vector_store()
        if embeddings is None:
            from aegis.config import get_settings

            embeddings = SentenceTransformerEmbeddings(model_name=get_settings().embedding_model)
        self.embeddings = embeddings
        self.chunker = chunker or DocumentChunker()

    def index_document(
        self,
        doc_id: str,
        title: str,
        text: str,
        source: str = "internal_kb",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        meta = metadata or {}
        meta["title"] = title
        meta["source"] = source

        chunks = self.chunker.chunk_text(text=text, doc_id=doc_id, metadata=meta)
        if not chunks:
            return 0

        chunk_texts = [c.text for c in chunks]
        embeddings = self.embeddings.embed_batch(chunk_texts)
        self.vector_store.add_chunks(chunks, embeddings)
        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_relevance: float = 0.25,
    ) -> List[RetrievedEvidence]:
        q_emb = self.embeddings.embed_text(query)
        # A wide candidate pool, so an exact identifier match can lift a chunk that the
        # embedding alone ranked low; the corpus is small, so this costs nothing.
        raw_results: List[VectorSearchResult] = self.vector_store.search(
            query_embedding=q_emb,
            top_k=max(top_k * 5, 20),
            min_score=min_relevance,
        )

        evidence_list: List[RetrievedEvidence] = []

        for r in raw_results:
            hybrid_score = min(1.0, r.score + lexical_boost(query, r.text))

            evidence_list.append(
                RetrievedEvidence(
                    chunk_id=r.chunk_id,
                    doc_id=r.doc_id,
                    title=r.metadata.get("title", r.doc_id),
                    source=r.metadata.get("source", "Internal Repository"),
                    content=r.text,
                    relevance_score=round(hybrid_score, 4),
                    metadata=r.metadata,
                )
            )

        evidence_list.sort(key=lambda x: x.relevance_score, reverse=True)
        return evidence_list[:top_k]


_global_kb: Optional[RAGKnowledgeBase] = None


def get_rag_knowledge_base() -> RAGKnowledgeBase:
    global _global_kb
    if _global_kb is None:
        _global_kb = RAGKnowledgeBase()
    return _global_kb


def set_rag_knowledge_base(kb: Optional[RAGKnowledgeBase]) -> None:
    """Replaces the shared knowledge base (None resets it). Used at startup and in tests."""
    global _global_kb
    _global_kb = kb
