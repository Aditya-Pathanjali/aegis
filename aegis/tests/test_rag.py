"""Unit tests for chunking, the in-memory vector store, retrieval and corpus loading."""

import numpy as np
import pytest

from aegis.rag.chunker import DocumentChunk, DocumentChunker
from aegis.rag.embeddings import HashingEmbeddings
from aegis.rag.ingest import ingest_corpus
from aegis.rag.retriever import RAGKnowledgeBase
from aegis.rag.vector_store import InMemoryVectorStore


def _kb() -> RAGKnowledgeBase:
    return RAGKnowledgeBase(vector_store=InMemoryVectorStore(), embeddings=HashingEmbeddings())


def test_chunker_basic():
    chunker = DocumentChunker(chunk_size=150, chunk_overlap=30)
    text = (
        "Paragraph 1 discusses industrial predictive maintenance and telemetry.\n\n"
        "Paragraph 2 discusses vibration spectrum analysis using Fast Fourier Transforms.\n\n"
        "Paragraph 3 discusses bearing lubrication degradation under extreme thermal stress."
    )
    chunks = chunker.chunk_text(text=text, doc_id="doc-test-1")
    assert len(chunks) >= 2
    assert all(c.doc_id == "doc-test-1" for c in chunks)


def test_embeddings_hashing():
    embedder = HashingEmbeddings(dimension=384)
    v1 = embedder.embed_text("vibration analysis and sensor failure")
    v2 = embedder.embed_text("vibration sensors in machinery")
    v3 = embedder.embed_text("culinary baking techniques and chocolate cake")

    assert len(v1) == 384
    assert np.dot(v1, v2) > np.dot(v1, v3)


def test_retrieval_ranks_relevant_above_irrelevant():
    kb = _kb()
    kb.index_document(
        doc_id="engine-manual",
        title="Engine Manual",
        text="High pressure compressor degradation raises exhaust gas temperature and fuel flow.",
    )
    kb.index_document(
        doc_id="cooking-recipe",
        title="Culinary Guide",
        text="Bake sourdough bread at 220 degrees Celsius with steam. Knead the dough thoroughly.",
    )

    results = kb.retrieve(query="compressor degradation exhaust gas temperature", top_k=2, min_relevance=-1.0)
    assert len(results) == 2
    assert results[0].doc_id == "engine-manual"
    assert results[0].relevance_score > results[1].relevance_score


def test_vector_store_get_chunk_and_replace():
    store = InMemoryVectorStore()
    chunk = DocumentChunk(chunk_id="c-1", doc_id="doc-1", text="Thermal sensor reading.", metadata={"title": "T"})
    store.add_chunks([chunk], [[1.0, 0.0]])
    assert store.get_chunk("c-1").text == "Thermal sensor reading."
    assert store.get_chunk("missing") is None

    # Adding the same chunk ID again replaces it rather than duplicating it.
    store.add_chunks([chunk.model_copy(update={"text": "Updated."})], [[0.0, 1.0]])
    assert store.get_chunk("c-1").text == "Updated."
    assert store.list_documents() == [{"doc_id": "doc-1", "title": "T", "source": "", "chunk_count": 1}]
    hits = store.search([0.0, 1.0], top_k=5)
    assert [h.chunk_id for h in hits] == ["c-1"]
    assert hits[0].score == pytest.approx(1.0)


def test_vector_store_empty_and_mismatched_input():
    store = InMemoryVectorStore()
    assert store.search([1.0, 0.0]) == []
    with pytest.raises(ValueError):
        store.add_chunks([DocumentChunk(chunk_id="a", doc_id="d", text="x")], [])


def test_ingest_is_idempotent_and_skips_readme(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "README.md").write_text("# Sources\n\nNot a source document.", encoding="utf-8")
    (corpus_dir / "doc1.md").write_text(
        "---\ntitle: Engine Guidelines\nsource_url: https://example.com/guide\n---\n\n"
        "Guidelines for turbofan monitoring and borescope inspection.",
        encoding="utf-8",
    )
    (corpus_dir / "doc2.md").write_text(
        "---\ntitle: Reliability Programs\nsource_url: https://example.com/rel\n---\n\n"
        "Reliability programs track removal rates and set inspection intervals.",
        encoding="utf-8",
    )

    kb = _kb()
    count1 = ingest_corpus(corpus_dir, kb=kb)
    assert count1 == 2
    docs = {d["doc_id"]: d for d in kb.vector_store.list_documents()}
    assert set(docs) == {"doc1", "doc2"}
    assert docs["doc1"]["title"] == "Engine Guidelines"
    assert docs["doc1"]["source"] == "https://example.com/guide"

    # Re-running ingest must not duplicate chunks.
    assert ingest_corpus(corpus_dir, kb=kb) == count1
    assert sum(d["chunk_count"] for d in kb.vector_store.list_documents()) == count1


def test_ingest_malformed_frontmatter_raises_with_filename(tmp_path):
    corpus_dir = tmp_path / "corpus_bad"
    corpus_dir.mkdir()

    bad_file = corpus_dir / "bad_syntax.md"
    bad_file.write_text("---\ntitle: [Unclosed list\nkey: value\n---\n\nBody text here", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Malformed front-matter in '.*bad_syntax\.md'"):
        ingest_corpus(corpus_dir, kb=_kb())

    bad_file.unlink()
    (corpus_dir / "scalar_meta.md").write_text("---\njust a string not a mapping\n---\n\nBody text", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Malformed front-matter in '.*scalar_meta\.md'"):
        ingest_corpus(corpus_dir, kb=_kb())


def test_exact_identifier_match_outranks_similar_text():
    from aegis.rag.retriever import lexical_boost

    assert lexical_boost("What does sensor_11 measure?", "sensor_11: Ps30, static pressure") >= 0.3
    assert lexical_boost("What does sensor_11 measure?", "sensor_12: phi, ratio of fuel flow") < 0.1

    kb = _kb()
    kb.index_document(doc_id="d12", title="Dictionary", text="sensor_12: phi, ratio of fuel flow to Ps30, in pps/psi.")
    kb.index_document(doc_id="d11", title="Dictionary", text="sensor_11: Ps30, static pressure at HPC outlet, in psia.")
    best = kb.retrieve("What does sensor_11 measure?", top_k=1, min_relevance=-1.0)[0]
    assert best.doc_id == "d11"


def test_chunk_overlap_starts_on_a_word():
    chunker = DocumentChunker(chunk_size=60, chunk_overlap=20)
    text = "alpha bravo charlie delta echo foxtrot golf.\n\nhotel india juliett kilo lima mike november."
    chunks = chunker.chunk_text(text=text, doc_id="d")
    assert len(chunks) == 2
    first_word = chunks[1].text.split()[0]
    assert first_word in text.split(), first_word
