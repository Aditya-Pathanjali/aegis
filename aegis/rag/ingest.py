"""Loads the Markdown reference corpus into document search."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from aegis.rag.retriever import RAGKnowledgeBase, get_rag_knowledge_base


def parse_markdown_with_frontmatter(content: str, file_path: str | Path = "<unknown>") -> Tuple[Dict[str, Any], str]:
    """Extracts front-matter metadata and body from a markdown document.

    Raises ValueError with the file name if front-matter is malformed.
    """
    frontmatter: Dict[str, Any] = {}
    body = content

    pattern = r"^---\s*\n(.*?)\n---\s*\n(.*)$"
    match = re.match(pattern, content, re.DOTALL)
    if match:
        raw_meta = match.group(1)
        body = match.group(2).strip()
        try:
            parsed = yaml.safe_load(raw_meta)
        except Exception as e:
            raise ValueError(f"Malformed front-matter in '{file_path}': {e}") from e
        if parsed is not None and not isinstance(parsed, dict):
            raise ValueError(
                f"Malformed front-matter in '{file_path}': expected YAML mapping, got {type(parsed).__name__}"
            )
        if isinstance(parsed, dict):
            frontmatter = parsed

    return frontmatter, body


def ingest_corpus(
    corpus_dir: str | Path,
    kb: Optional[RAGKnowledgeBase] = None,
) -> int:
    """Indexes every Markdown file in corpus_dir. Returns the number of chunks indexed.

    Chunk IDs are `<file stem>_chunk_<n>`, so re-ingesting the same files replaces chunks
    instead of duplicating them.
    """
    path = Path(corpus_dir)
    if not path.exists():
        raise FileNotFoundError(f"Corpus directory not found: {path}")

    parsed_docs = []
    for file_path in sorted(path.rglob("*.md")):
        if file_path.name.lower() == "readme.md":
            continue  # The corpus README describes the sources; it is not a source itself.
        content = file_path.read_text(encoding="utf-8")
        meta, body = parse_markdown_with_frontmatter(content, file_path=file_path)
        parsed_docs.append((file_path, meta, body))

    if not parsed_docs:
        return 0

    kb = kb or get_rag_knowledge_base()
    total = 0
    for file_path, meta, body in parsed_docs:
        source_url = meta.get("source_url") or file_path.name
        total += kb.index_document(
            doc_id=file_path.stem,
            title=str(meta.get("title", file_path.stem)),
            text=body,
            source=str(source_url),
            metadata={"source_url": source_url, "publisher": meta.get("publisher", "")},
        )
    return total
