"""
Text chunker for conventional RAG.

Strategy: sentence-aware chunking that respects sentence boundaries from
HotpotQA (which provides pre-tokenised sentences).  Falls back to
word-count splitting when sentence list is not available.

Chunk size and overlap are configurable.  All chunks preserve:
  - Original doc_id
  - Original title
  - Sentence indices that the chunk covers
  - Character offset range
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str           # "{doc_id}_{start_sent}_{end_sent}"
    doc_id: str
    title: str
    text: str
    sent_start: int         # inclusive
    sent_end: int           # exclusive
    token_count: int        # approximate


def _approx_tokens(text: str) -> int:
    """Word-based token approximation."""
    return len(text.split())


def chunk_document_by_sentences(
    doc: dict,
    chunk_size: int = 200,
    chunk_overlap: int = 50,
) -> list[Chunk]:
    """
    Chunk a document using its sentence list.

    Args:
        doc:          Document dict with 'doc_id', 'title', 'sentences'.
        chunk_size:   Target token count per chunk.
        chunk_overlap: Overlap in tokens between consecutive chunks.

    Returns:
        List of Chunk objects.  Minimum one chunk per document.
    """
    doc_id = doc["doc_id"]
    title = doc["title"]
    sentences = doc.get("sentences", [])

    if not sentences:
        # Fallback: use full text as a single chunk
        text = doc.get("text", "")
        if not text:
            return []
        return [
            Chunk(
                chunk_id=f"{doc_id}_0_1",
                doc_id=doc_id,
                title=title,
                text=text,
                sent_start=0,
                sent_end=1,
                token_count=_approx_tokens(text),
            )
        ]

    chunks: list[Chunk] = []
    start_idx = 0

    while start_idx < len(sentences):
        current_tokens = 0
        end_idx = start_idx

        # Grow window until chunk_size is reached
        while end_idx < len(sentences):
            sent_tokens = _approx_tokens(sentences[end_idx])
            if current_tokens + sent_tokens > chunk_size and end_idx > start_idx:
                break
            current_tokens += sent_tokens
            end_idx += 1

        chunk_text = " ".join(sentences[start_idx:end_idx])
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}_{start_idx}_{end_idx}",
                doc_id=doc_id,
                title=title,
                text=chunk_text,
                sent_start=start_idx,
                sent_end=end_idx,
                token_count=current_tokens,
            )
        )

        # Advance start, keeping overlap
        overlap_tokens = 0
        new_start = end_idx
        for i in range(end_idx - 1, start_idx - 1, -1):
            overlap_tokens += _approx_tokens(sentences[i])
            if overlap_tokens >= chunk_overlap:
                new_start = i
                break

        # Prevent infinite loop: always advance by at least one sentence
        if new_start <= start_idx:
            new_start = start_idx + 1

        start_idx = new_start

    return chunks


def chunk_collection(
    collection: dict[str, dict],
    chunk_size: int = 200,
    chunk_overlap: int = 50,
) -> list[Chunk]:
    """
    Chunk an entire document collection.

    Returns all chunks with preserved provenance.
    """
    all_chunks: list[Chunk] = []
    for doc in collection.values():
        doc_chunks = chunk_document_by_sentences(doc, chunk_size, chunk_overlap)
        all_chunks.extend(doc_chunks)

    logger.info(
        "Chunked %d documents into %d chunks (size=%d, overlap=%d).",
        len(collection), len(all_chunks), chunk_size, chunk_overlap,
    )
    return all_chunks
