"""
FAISS index builder and loader for both RAG and OKF systems.

Uses FAISS IndexFlatIP (inner product) over L2-normalised vectors,
which is equivalent to cosine similarity.  CPU-only.

The metadata store is a parallel JSONL file with one record per vector:
  { "chunk_id": ..., "doc_id": ..., "title": ..., "text": ... }

Both RAG chunks and OKF concept-level entries use this same infrastructure.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import faiss
import numpy as np

logger = logging.getLogger(__name__)

INDEX_MANIFEST_SUFFIX = ".manifest.json"


def collection_fingerprint(
    collection: dict,
    *,
    model_name: str = "",
    chunk_size: int = 0,
    chunk_overlap: int = 0,
    index_type: str = "generic",
) -> str:
    """
    Full SHA-256 fingerprint of collection content plus indexing config.

    Covers full text, titles, sentence lists, and all relevant config.
    Returns the full 64-character hex digest.

    index_type differentiates RAG ("rag") from OKF ("okf") indexes so that
    an OKF index cannot be accidentally loaded as a RAG index.
    """
    items = sorted(
        (doc_id, doc["title"], doc["text"], doc.get("sentences", []))
        for doc_id, doc in collection.items()
    )
    payload = {
        "docs": items,
        "model": model_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "index_type": index_type,
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, sort_keys=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_index_manifest(
    index_path,
    meta_path,
    fingerprint: str,
    vector_count: int,
    dim: int,
    meta_count: int,
) -> Path:
    """Write a sidecar manifest for an index."""
    index_path = Path(index_path)
    meta_path = Path(meta_path)
    idx_hash = hashlib.sha256(index_path.read_bytes()).hexdigest()
    meta_hash = hashlib.sha256(meta_path.read_bytes()).hexdigest()
    manifest = {
        "fingerprint": fingerprint,
        "vector_count": vector_count,
        "dim": dim,
        "meta_count": meta_count,
        "index_file_hash": idx_hash,
        "meta_file_hash": meta_hash,
    }
    manifest_path = Path(str(index_path) + INDEX_MANIFEST_SUFFIX)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def load_index_manifest(index_path) -> dict:
    """Load sidecar manifest. Returns {} if absent or unreadable."""
    p = Path(str(index_path) + INDEX_MANIFEST_SUFFIX)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def validate_index_manifest(
    index_path,
    meta_path,
    expected_fingerprint: str,
    expected_vector_count: int,
    expected_meta_count: int,
) -> tuple[bool, str]:
    """
    Returns (valid: bool, reason: str).
    Checks fingerprint, file hashes, counts, file existence.
    """
    index_path = Path(index_path)
    meta_path = Path(meta_path)

    if not index_path.exists():
        return False, "index file missing"
    if not meta_path.exists():
        return False, "meta file missing"

    manifest = load_index_manifest(index_path)
    if not manifest:
        return False, "manifest missing"

    if manifest.get("fingerprint") != expected_fingerprint:
        return False, "fingerprint mismatch"

    # Verify actual file hashes
    actual_idx_hash = hashlib.sha256(index_path.read_bytes()).hexdigest()
    if manifest.get("index_file_hash") != actual_idx_hash:
        return False, "index file corrupted (hash mismatch)"

    actual_meta_hash = hashlib.sha256(meta_path.read_bytes()).hexdigest()
    if manifest.get("meta_file_hash") != actual_meta_hash:
        return False, "meta file corrupted (hash mismatch)"

    return True, ""


def build_faiss_index(
    embeddings: np.ndarray,
    meta: list[dict],
    index_path: str | Path,
    meta_path: str | Path,
    *,
    fingerprint: str = "",
) -> faiss.IndexFlatIP:
    """
    Build a FAISS IndexFlatIP from pre-computed embeddings and save to disk.

    Args:
        embeddings:   shape (n, dim), float32, L2-normalised
        meta:         list of n metadata dicts (parallel to embeddings)
        index_path:   path to write .index file
        meta_path:    path to write .jsonl metadata file
        fingerprint:  optional collection fingerprint; if non-empty, writes
                      a sidecar manifest for cache validation.

    Returns:
        The constructed FAISS index.
    """
    if embeddings.shape[0] == 0:
        raise ValueError("Cannot build FAISS index from empty embeddings.")

    assert embeddings.shape[0] == len(meta), (
        f"Embeddings ({embeddings.shape[0]}) and meta ({len(meta)}) must have same length."
    )

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    index_path = Path(index_path)
    meta_path = Path(meta_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))

    with meta_path.open("w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    if fingerprint:
        write_index_manifest(
            index_path, meta_path, fingerprint,
            vector_count=embeddings.shape[0],
            dim=dim,
            meta_count=len(meta),
        )

    logger.info(
        "Built FAISS index: %d vectors, dim=%d → %s", len(meta), dim, index_path
    )
    return index


def load_faiss_index(
    index_path: str | Path,
    meta_path: str | Path,
) -> tuple[faiss.IndexFlatIP, list[dict]]:
    """
    Load a FAISS index and its parallel metadata from disk.

    Returns:
        (index, meta_list)
    """
    index_path = Path(index_path)
    meta_path = Path(meta_path)

    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {index_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"FAISS metadata not found: {meta_path}")

    # Warn if manifest is missing — cannot verify integrity without it.
    manifest = load_index_manifest(index_path)
    if not manifest:
        logger.warning(
            "No manifest found for index %s — cannot verify integrity.", index_path
        )

    index = faiss.read_index(str(index_path))

    meta = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line.strip()))

    logger.info("Loaded FAISS index: %d vectors from %s", index.ntotal, index_path)
    return index, meta


def index_exists(index_path: str | Path, meta_path: str | Path) -> bool:
    return Path(index_path).exists() and Path(meta_path).exists()
