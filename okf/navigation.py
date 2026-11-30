"""
OKF Structural Navigation
=========================

Implements the retrieval navigation policy for System B (OKF structural retrieval).

Navigation policy (explicit and reproducible):
  1. INITIAL RETRIEVAL: embed the query and retrieve the top-k most similar
     concept files using FAISS cosine similarity.
  2. EXPAND: for each initially retrieved concept, read its
     x-okf-linked-concepts frontmatter list (verbatim title-mention links).
  3. PRIORITISE candidates: score each linked concept by relevance to the
     query (dot product of their stored embedding with the query embedding).
  4. NAVIGATE: visit the highest-scoring unvisited linked concept, add its
     text to the evidence buffer, repeat up to max_depth hops from each
     initial result.
  5. BUDGET: stop adding evidence when the token budget is exhausted.
  6. LOOP PREVENTION: maintain a visited set; never re-visit a concept.

Structural references used:
  - x-okf-linked-concepts in concept frontmatter (verbatim title mentions)
  - Standard Markdown links in the body (§6.1) — parsed as a secondary source

We do NOT use:
  - LLM-generated relationships
  - Knowledge graph construction
  - Entity extraction
  - Semantic triple extraction
  - Any evaluation labels

The navigation path for each question is logged for analysis.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class NavigationStep:
    doc_id: str
    title: str
    source: str          # "initial_retrieval" | "link_navigation"
    hop_depth: int
    relevance_score: float
    token_count: int
    text: str
    sentence_count: int = 0   # number of sentences in the source document


@dataclass
class NavigationResult:
    question_id: str
    question: str
    steps: list[NavigationStep] = field(default_factory=list)
    total_tokens: int = 0
    navigation_path: list[str] = field(default_factory=list)  # doc_ids in order
    retrieval_latency: float = 0.0

    @property
    def evidence_text(self) -> str:
        return "\n\n".join(
            f"[{s.title}]\n{s.text}" for s in self.steps
        )

    @property
    def retrieved_doc_ids(self) -> list[str]:
        return [s.doc_id for s in self.steps]

    @property
    def retrieved_titles(self) -> list[str]:
        return [s.title for s in self.steps]


def _count_tokens(text: str) -> int:
    """
    Approximate word count used as a proxy for context budget enforcement.

    Both RAG and OKF use this same function so the budget is applied
    consistently.  This is a *word count*, not a subword token count.
    The actual number of subword tokens consumed by the LLM will be
    approximately 1.2–1.4× higher.  The budget is labelled
    'context_token_budget' in config for consistency with common
    RAG terminology, but its value is treated as a word count here.
    """
    return len(text.split())


def _load_frontmatter(concept_path: Path) -> dict[str, Any]:
    """Parse YAML frontmatter from an OKF concept file."""
    text = concept_path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    parts = text[3:].split("\n---\n", 1)
    if len(parts) < 2:
        return {}
    try:
        fm = yaml.safe_load(parts[0])
        return fm if isinstance(fm, dict) else {}
    except yaml.YAMLError:
        return {}


def _load_body(concept_path: Path) -> str:
    """Extract the body text from an OKF concept file."""
    text = concept_path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return text
    parts = text[3:].split("\n---\n", 1)
    return parts[1] if len(parts) > 1 else ""


def _get_body_links(body: str) -> list[str]:
    """
    Extract internal link targets from a Markdown body.
    Returns filenames (without .md extension as doc_id).
    """
    md_links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", body)
    doc_ids = []
    for _, target in md_links:
        if target.startswith(("http://", "https://", "#")):
            continue
        doc_id = target.replace(".md", "")
        doc_ids.append(doc_id)
    return doc_ids


class OKFNavigator:
    """
    Navigates the OKF concept bundle to retrieve evidence for a question.

    Uses a FAISS index for initial retrieval and query-relevance scoring
    during navigation expansion.
    """

    def __init__(
        self,
        bundle_dir: str | Path,
        faiss_index,
        meta: list[dict],       # parallel list to faiss index: {doc_id, title, text}
        embedder,               # has .encode(texts) -> np.ndarray
        initial_k: int = 5,
        max_nav_depth: int = 3,
        token_budget: int = 2048,
    ):
        self.bundle_dir = Path(bundle_dir)
        self.faiss_index = faiss_index
        self.meta = meta
        self.embedder = embedder
        self.initial_k = initial_k
        self.max_nav_depth = max_nav_depth
        self.token_budget = token_budget

        # Build lookup: doc_id -> index position in meta
        self._id_to_meta_idx: dict[str, int] = {
            m["doc_id"]: i for i, m in enumerate(meta)
        }

    def _embed_query(self, query: str) -> np.ndarray:
        vec = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        return vec[0].astype("float32")  # shape (dim,), float32

    def _score_candidates(
        self, query_vec: np.ndarray, doc_ids: list[str]
    ) -> list[tuple[str, float]]:
        """Score a list of doc_ids against the query vector."""
        scored = []
        for doc_id in doc_ids:
            idx = self._id_to_meta_idx.get(doc_id)
            if idx is None:
                continue
            # Retrieve stored embedding from FAISS
            stored = self.faiss_index.reconstruct(idx)  # shape (dim,)
            score = float(np.dot(query_vec, stored))
            scored.append((doc_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _get_linked_concepts(self, doc_id: str) -> list[str]:
        """
        Get all concept IDs linked from a concept via:
          1. x-okf-linked-concepts frontmatter (title mentions)
          2. Internal Markdown body links (§6.1)
        Returns deduplicated list.
        """
        concept_path = self.bundle_dir / (doc_id + ".md")
        if not concept_path.exists():
            return []

        fm = _load_frontmatter(concept_path)
        fm_links = fm.get("x-okf-linked-concepts", [])
        if not isinstance(fm_links, list):
            fm_links = []

        body = _load_body(concept_path)
        body_links = _get_body_links(body)

        all_links = list(dict.fromkeys(fm_links + body_links))  # deduplicated, ordered
        return [lid for lid in all_links if lid in self._id_to_meta_idx]

    def navigate(self, question_id: str, question: str) -> NavigationResult:
        """
        Execute the full navigation pipeline for one question.
        Returns a NavigationResult with all evidence gathered.
        """
        t0 = time.perf_counter()
        result = NavigationResult(question_id=question_id, question=question)
        visited: set[str] = set()

        query_vec = self._embed_query(question)

        # --- Stage 1: Initial FAISS retrieval ---
        k = min(self.initial_k, len(self.meta))
        distances, indices = self.faiss_index.search(
            query_vec.reshape(1, -1).astype("float32"), k
        )

        initial_hits: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            m = self.meta[idx]
            initial_hits.append((m["doc_id"], float(dist)))

        # --- Stage 2: Add initial hits to evidence ---
        for doc_id, score in initial_hits:
            if result.total_tokens >= self.token_budget:
                break
            if doc_id in visited:
                continue
            visited.add(doc_id)

            m = self.meta[self._id_to_meta_idx[doc_id]]
            tok = _count_tokens(m["text"])
            if result.total_tokens + tok > self.token_budget:
                # partial inclusion not supported — skip
                continue

            result.steps.append(
                NavigationStep(
                    doc_id=doc_id,
                    title=m["title"],
                    source="initial_retrieval",
                    hop_depth=0,
                    relevance_score=score,
                    token_count=tok,
                    text=m["text"],
                    sentence_count=m.get("sentence_count", 0),
                )
            )
            result.navigation_path.append(doc_id)
            result.total_tokens += tok

        # --- Stage 3: Structural navigation ---
        # For each initially retrieved concept, expand through its links
        to_expand = [step.doc_id for step in result.steps]

        for depth in range(1, self.max_nav_depth + 1):
            if result.total_tokens >= self.token_budget:
                break
            if not to_expand:
                break

            # Collect all candidate linked concepts from current frontier
            candidates: list[str] = []
            for doc_id in to_expand:
                linked = self._get_linked_concepts(doc_id)
                for lid in linked:
                    if lid not in visited:
                        candidates.append(lid)

            if not candidates:
                break

            # Score all candidates by query relevance
            candidates = list(dict.fromkeys(candidates))  # deduplicate
            scored = self._score_candidates(query_vec, candidates)

            next_frontier: list[str] = []
            for doc_id, score in scored:
                if result.total_tokens >= self.token_budget:
                    break
                if doc_id in visited:
                    continue
                visited.add(doc_id)

                idx = self._id_to_meta_idx.get(doc_id)
                if idx is None:
                    continue
                m = self.meta[idx]
                tok = _count_tokens(m["text"])
                if result.total_tokens + tok > self.token_budget:
                    continue

                result.steps.append(
                    NavigationStep(
                        doc_id=doc_id,
                        title=m["title"],
                        source="link_navigation",
                        hop_depth=depth,
                        relevance_score=score,
                        token_count=tok,
                        text=m["text"],
                        sentence_count=m.get("sentence_count", 0),
                    )
                )
                result.navigation_path.append(doc_id)
                result.total_tokens += tok
                next_frontier.append(doc_id)

            to_expand = next_frontier

        result.retrieval_latency = time.perf_counter() - t0
        logger.debug(
            "OKF navigation [%s]: %d steps, %d tokens, %.3fs",
            question_id, len(result.steps), result.total_tokens, result.retrieval_latency,
        )
        return result
