"""
RAG retrieval pipeline entry point.

Wraps RAGRetriever with index loading and optional index building.

CACHE SAFETY
============
When an existing FAISS index is found, its sidecar manifest (.manifest.json)
is inspected for a 'fingerprint' key that records the full collection content
hash at build time.  If the current collection or configuration differs from
the manifest, the index is rebuilt automatically.  This prevents stale indexes
from silently returning results for a different corpus.
"""

from __future__ import annotations

import logging
from pathlib import Path

from rag.chunker import chunk_collection
from rag.embeddings import embed_texts, get_embedder
from rag.indexer import (
    build_faiss_index,
    collection_fingerprint,
    index_exists,
    load_faiss_index,
    validate_index_manifest,
    write_index_manifest,
)
from rag.retriever import RAGRetriever

logger = logging.getLogger(__name__)


def build_rag_index(
    collection: dict[str, dict],
    index_path: str | Path,
    meta_path: str | Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunk_size: int = 200,
    chunk_overlap: int = 50,
) -> tuple:
    """
    Build FAISS index from document collection.
    Returns (faiss_index, meta_list).
    """
    logger.info("Building RAG chunks and embeddings …")
    chunks = chunk_collection(collection, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    fingerprint = collection_fingerprint(
        collection,
        model_name=model_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        index_type="rag",
    )
    texts = [c.text for c in chunks]
    meta = [
        {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "title": c.title,
            "text": c.text,
            "sent_start": c.sent_start,
            "sent_end": c.sent_end,
        }
        for c in chunks
    ]

    logger.info("Embedding %d chunks …", len(texts))
    embeddings = embed_texts(texts, model_name=model_name, show_progress=True)

    index = build_faiss_index(
        embeddings, meta, index_path, meta_path, fingerprint=fingerprint
    )
    return index, meta


def get_rag_retriever(
    collection: dict[str, dict],
    index_path: str | Path,
    meta_path: str | Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunk_size: int = 200,
    chunk_overlap: int = 50,
    top_k: int = 10,
    token_budget: int = 2048,
    force_rebuild: bool = False,
) -> RAGRetriever:
    """
    Get a ready-to-use RAGRetriever, building the index if necessary.

    Rebuilds automatically if the collection fingerprint does not match
    the stored index manifest.
    """
    index_path = Path(index_path)
    meta_path = Path(meta_path)
    expected_fp = collection_fingerprint(
        collection,
        model_name=model_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        index_type="rag",
    )

    cache_valid, reason = validate_index_manifest(
        index_path, meta_path, expected_fp, 0, 0
    )

    needs_rebuild = (
        force_rebuild
        or not index_exists(index_path, meta_path)
        or not cache_valid
    )

    if needs_rebuild:
        if index_exists(index_path, meta_path):
            logger.warning(
                "RAG index invalid (%s) — rebuilding index for updated collection.",
                reason,
            )
        index, meta = build_rag_index(
            collection, index_path, meta_path, model_name, chunk_size, chunk_overlap
        )
    else:
        logger.info("Loading existing RAG FAISS index (manifest verified) …")
        index, meta = load_faiss_index(index_path, meta_path)

    embedder = get_embedder(model_name)
    return RAGRetriever(
        faiss_index=index,
        meta=meta,
        embedder=embedder,
        top_k=top_k,
        token_budget=token_budget,
    )
