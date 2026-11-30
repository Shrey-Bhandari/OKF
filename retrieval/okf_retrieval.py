"""
OKF structural retrieval pipeline entry point.

Wraps OKFNavigator with index loading, OKF bundle conversion, and
optional index building for concept-level (not chunk-level) embeddings.

Each OKF concept corresponds to a whole document (not a chunk).  OKF structural
navigation operates at the document level and uses x-okf-linked-concepts links
(verbatim title-mention cross-references) to traverse to related documents.

CACHE SAFETY
============
The FAISS index sidecar manifest records a full collection fingerprint so that
a changed corpus triggers an automatic rebuild.  index_type="okf" prevents
an OKF index from being loaded as a RAG index.
"""

from __future__ import annotations

import logging
from pathlib import Path

from okf.navigation import OKFNavigator
from rag.embeddings import embed_texts, get_embedder
from rag.indexer import (
    build_faiss_index,
    collection_fingerprint,
    index_exists,
    load_faiss_index,
    validate_index_manifest,
)

logger = logging.getLogger(__name__)


def build_okf_index(
    collection: dict[str, dict],
    index_path: str | Path,
    meta_path: str | Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> tuple:
    """
    Build a FAISS index over OKF concept documents (one entry per document).
    Returns (faiss_index, meta_list).
    """
    logger.info("Embedding %d OKF concept documents …", len(collection))
    fingerprint = collection_fingerprint(
        collection,
        model_name=model_name,
        index_type="okf",
    )

    texts = []
    meta = []
    for doc_id, doc in collection.items():
        texts.append(doc["text"])
        meta.append({
            "doc_id": doc_id,
            "title": doc["title"],
            "text": doc["text"],
            "sentence_count": len(doc.get("sentences", [])),
        })

    embeddings = embed_texts(texts, model_name=model_name, show_progress=True)
    index = build_faiss_index(
        embeddings, meta, index_path, meta_path, fingerprint=fingerprint
    )
    return index, meta


def get_okf_navigator(
    collection: dict[str, dict],
    bundle_dir: str | Path,
    index_path: str | Path,
    meta_path: str | Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    initial_k: int = 5,
    max_nav_depth: int = 3,
    token_budget: int = 2048,
    force_rebuild: bool = False,
) -> OKFNavigator:
    """
    Get a ready-to-use OKFNavigator, building the index if necessary.
    Rebuilds automatically if the collection fingerprint does not match.
    """
    index_path = Path(index_path)
    meta_path = Path(meta_path)
    expected_fp = collection_fingerprint(
        collection,
        model_name=model_name,
        index_type="okf",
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
                "OKF index invalid (%s) — rebuilding index for updated collection.",
                reason,
            )
        index, meta = build_okf_index(collection, index_path, meta_path, model_name)
    else:
        logger.info("Loading existing OKF FAISS index (manifest verified) …")
        index, meta = load_faiss_index(index_path, meta_path)

    embedder = get_embedder(model_name)
    return OKFNavigator(
        bundle_dir=bundle_dir,
        faiss_index=index,
        meta=meta,
        embedder=embedder,
        initial_k=initial_k,
        max_nav_depth=max_nav_depth,
        token_budget=token_budget,
    )
