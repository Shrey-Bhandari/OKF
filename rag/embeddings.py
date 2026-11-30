"""
Local embedding generation using sentence-transformers.

Model: sentence-transformers/all-MiniLM-L6-v2
  - 384-dimensional embeddings
  - Runs fully locally (no API)
  - ~90 MB model download on first use
  - Suitable for FAISS cosine-similarity retrieval

All embeddings are L2-normalised so that inner product == cosine similarity.
"""

from __future__ import annotations

import logging
import numpy as np

logger = logging.getLogger(__name__)

_EMBEDDER_CACHE: dict[str, object] = {}


def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Load (and cache) a SentenceTransformer model.
    Downloads on first call; subsequent calls reuse the cached instance.
    """
    if model_name in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[model_name]

    logger.info("Loading embedding model: %s …", model_name)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    _EMBEDDER_CACHE[model_name] = model
    logger.info("Embedding model loaded.")
    return model


def embed_texts(
    texts: list[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 256,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Embed a list of texts.

    Returns:
        np.ndarray of shape (n, 384), dtype float32, L2-normalised.
    """
    model = get_embedder(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return embeddings.astype("float32")


def embed_query(
    query: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> np.ndarray:
    """Embed a single query string. Returns shape (384,) float32."""
    return embed_texts([query], model_name=model_name)[0]
