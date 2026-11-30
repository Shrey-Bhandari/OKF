"""
Conventional RAG retriever (System A).

Pipeline:
  1. Embed the question.
  2. FAISS top-k retrieval over document chunks.
  3. Deduplicate by doc_id (keep highest-scoring chunk per document).
  4. Select evidence under a configurable token budget.
  5. Return structured retrieval results.

Preserves doc_id and chunk-level sentence references for evaluation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


def _approx_tokens(text: str) -> int:
    """
    Word count used as a proxy for context budget enforcement.

    Both RAG and OKF enforce the same budget using this function.
    This is a word count, not a subword token count.  The actual LLM
    token count will be ~1.2–1.4× higher.
    """
    return len(text.split())


@dataclass
class RAGHit:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    score: float
    token_count: int


@dataclass
class RAGResult:
    question_id: str
    question: str
    hits: list[RAGHit] = field(default_factory=list)
    total_tokens: int = 0
    retrieval_latency: float = 0.0

    @property
    def evidence_text(self) -> str:
        return "\n\n".join(f"[{h.title}]\n{h.text}" for h in self.hits)

    @property
    def retrieved_doc_ids(self) -> list[str]:
        # Deduplicated doc IDs in retrieval order
        seen = set()
        ids = []
        for h in self.hits:
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                ids.append(h.doc_id)
        return ids

    @property
    def retrieved_titles(self) -> list[str]:
        seen = set()
        titles = []
        for h in self.hits:
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                titles.append(h.title)
        return titles


class RAGRetriever:
    """
    FAISS-backed chunk retriever for conventional RAG.
    """

    def __init__(
        self,
        faiss_index,
        meta: list[dict],       # parallel to faiss index: {chunk_id, doc_id, title, text}
        embedder,               # has .encode(texts, normalize_embeddings=True)
        top_k: int = 10,
        token_budget: int = 2048,
    ):
        self.faiss_index = faiss_index
        self.meta = meta
        self.embedder = embedder
        self.top_k = top_k
        self.token_budget = token_budget

    def retrieve(self, question_id: str, question: str) -> RAGResult:
        t0 = time.perf_counter()
        result = RAGResult(question_id=question_id, question=question)

        # Embed query
        q_vec = self.embedder.encode(
            [question], normalize_embeddings=True
        ).astype("float32")

        # FAISS search — retrieve more candidates than top_k to allow dedup
        k = min(self.top_k * 3, len(self.meta))
        distances, indices = self.faiss_index.search(q_vec, k)

        hits: list[RAGHit] = []
        seen_docs: dict[str, float] = {}  # doc_id -> best score so far

        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            m = self.meta[idx]
            doc_id = m["doc_id"]
            score = float(dist)

            # Keep best-scoring chunk per document
            if doc_id in seen_docs:
                if score <= seen_docs[doc_id]:
                    continue
                seen_docs[doc_id] = score
                # Remove the previous hit for this doc
                hits = [h for h in hits if h.doc_id != doc_id]
            else:
                seen_docs[doc_id] = score

            hits.append(
                RAGHit(
                    chunk_id=m.get("chunk_id", m["doc_id"]),
                    doc_id=doc_id,
                    title=m["title"],
                    text=m["text"],
                    score=score,
                    token_count=_approx_tokens(m["text"]),
                )
            )

        # Sort by score descending, limit to top_k documents
        hits.sort(key=lambda h: h.score, reverse=True)
        hits = hits[: self.top_k]

        # Apply token budget
        for hit in hits:
            if result.total_tokens + hit.token_count > self.token_budget:
                break
            result.hits.append(hit)
            result.total_tokens += hit.token_count

        result.retrieval_latency = time.perf_counter() - t0
        logger.debug(
            "RAG retrieve [%s]: %d hits, %d tokens, %.3fs",
            question_id, len(result.hits), result.total_tokens, result.retrieval_latency,
        )
        return result
