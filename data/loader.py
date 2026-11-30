"""
HotpotQA dataset loader and document preparation.

Preserves:
  - Original document IDs (derived from title)
  - Document titles
  - Original sentence-tokenised text
  - Source metadata
  - Supporting facts (kept separate; never used for retrieval)

The dataset format per record:
  {
    "_id": str,
    "question": str,
    "answer": str,
    "type": str,          # "bridge" | "comparison"
    "level": str,         # "easy" | "medium" | "hard"
    "supporting_facts": [[title, sent_idx], ...],
    "context": [[title, [sent0, sent1, ...]], ...]
  }

NOTE on hyperlinks:
  HotpotQA distractor-setting context paragraphs are plain text with no
  embedded hyperlinks.  The full-wiki setting also ships the same stripped
  sentences.  Original Wikipedia wikilinks are NOT present in the distributed
  dataset.  OKF structural links are therefore derived only from intra-corpus
  co-occurrence (title mentions in sentences), which is documented as a
  limitation in the experiment report.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import unicodedata
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models (plain dicts — no external deps needed here)
# ---------------------------------------------------------------------------

def make_document(title: str, sentences: list[str], doc_id: str | None = None) -> dict:
    """Create a normalised document dict from a HotpotQA context entry.

    Args:
        title:     Wikipedia article title.
        sentences: Pre-tokenised sentence list.
        doc_id:    Optional explicit doc_id.  If None, title_to_id(title) is used.
    """
    if doc_id is None:
        doc_id = title_to_id(title)
    text = " ".join(sentences)
    return {
        "doc_id": doc_id,
        "title": title,
        "sentences": sentences,
        "text": text,
        "source": "hotpotqa",
    }


def title_to_id(title: str) -> str:
    """Convert a Wikipedia article title to a filesystem-safe identifier."""
    s = unicodedata.normalize("NFKD", title)
    s = re.sub(r"[^\w\s-]", "", s, flags=re.ASCII)
    s = re.sub(r"[\s]+", "_", s.strip())
    return s[:128]  # cap length


def title_to_id_safe(title: str, existing_ids: dict[str, str]) -> str:
    """
    Return a collision-free document ID for title.

    Calls title_to_id(title) as the base.  If that base ID is already in
    existing_ids AND the existing entry maps to a different title, appends
    a deterministic 6-hex suffix derived from SHA-256 of the full title string.

    Args:
        title:        The Wikipedia article title to convert.
        existing_ids: Mapping of {doc_id -> title} for already-assigned IDs.
                      This dict is NOT mutated here; callers must update it.

    Returns:
        A doc_id string guaranteed not to collide with any entry in existing_ids
        that has a different title.
    """
    base = title_to_id(title)
    if base not in existing_ids or existing_ids[base] == title:
        return base
    # Collision with a different title: append a 6-hex suffix from SHA-256.
    suffix = hashlib.sha256(title.encode("utf-8")).hexdigest()[:6]
    return f"{base}_{suffix}"


def build_title_to_docid_map(collection: dict[str, dict]) -> dict[str, str]:
    """
    Build a mapping from Wikipedia article title to doc_id.

    Returns: {title: doc_id}
    """
    return {doc["title"]: doc_id for doc_id, doc in collection.items()}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_hotpotqa(path: str | Path, max_records: int | None = None) -> list[dict]:
    """Load HotpotQA JSON file. Returns list of records."""
    path = Path(path)
    logger.info("Loading HotpotQA from %s …", path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if max_records is not None:
        data = data[:max_records]
    logger.info("Loaded %d records from %s", len(data), path.name)
    return data


def stream_hotpotqa(path: str | Path) -> Iterator[dict]:
    """Memory-efficient streaming loader (useful for very large train files)."""
    path = Path(path)
    # HotpotQA is a JSON array — we use ijson if available, else load normally
    try:
        import ijson  # type: ignore
        with path.open("rb") as f:
            for record in ijson.items(f, "item"):
                yield record
    except ImportError:
        logger.warning("ijson not installed; loading whole file into memory.")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        yield from data


def sample_records(
    records: list[dict],
    n: int,
    seed: int = 42,
    *,
    already_sampled_ids: set[str] | None = None,
) -> list[dict]:
    """
    Draw a deterministic sample of n records.
    If already_sampled_ids is provided, exclude those IDs first (for
    train/eval split without overlap).
    """
    rng = random.Random(seed)
    pool = records
    if already_sampled_ids:
        pool = [r for r in pool if r["_id"] not in already_sampled_ids]
    if len(pool) < n:
        logger.warning(
            "Requested %d samples but only %d available; using all.", n, len(pool)
        )
        return pool
    return rng.sample(pool, n)


# ---------------------------------------------------------------------------
# Document collection builder
# ---------------------------------------------------------------------------

def build_document_collection(records: list[dict]) -> dict[str, dict]:
    """
    Extract all unique documents from a list of HotpotQA records.

    Returns a dict mapping doc_id -> document dict.

    DEDUPLICATION POLICY
    --------------------
    When two distinct Wikipedia article titles sanitise to the same base doc_id
    via title_to_id(), title_to_id_safe() assigns the second title a
    collision-free ID by appending a 6-hex SHA-256 suffix.  No document is
    silently dropped.  Collisions are logged as WARNINGs and recorded in
    collision_log (a module-level list).

    When the same title appears more than once with different sentence text,
    the longer version is kept.  This is logged as a content-duplicate warning.
    """
    collection: dict[str, dict] = {}
    # Maps doc_id -> title for safe-ID generation
    id_to_title: dict[str, str] = {}
    collision_log: list[dict] = []
    content_duplicates = 0

    for record in records:
        for title, sentences in record.get("context", []):
            doc_id = title_to_id_safe(title, id_to_title)

            if doc_id not in id_to_title:
                # Check whether the base ID already exists under a different title
                base_id = title_to_id(title)
                if base_id in id_to_title and id_to_title[base_id] != title:
                    # This title got a suffix — log it
                    entry = {
                        "base_id": base_id,
                        "title1": id_to_title[base_id],
                        "title2": title,
                        "assigned_id": doc_id,
                    }
                    collision_log.append(entry)
                    logger.warning(
                        "Title collision: base_id=%r is shared by %r (kept as %r) "
                        "and %r (assigned %r).",
                        base_id, id_to_title[base_id], base_id, title, doc_id,
                    )

            doc = make_document(title, sentences, doc_id=doc_id)

            if doc_id in collection:
                existing = collection[doc_id]
                if existing["title"] != title:
                    # Should not happen with safe IDs, but guard anyway.
                    logger.warning(
                        "Unexpected doc_id conflict after safe assignment: "
                        "doc_id=%r title=%r vs %r — skipping.",
                        doc_id, existing["title"], title,
                    )
                    continue
                elif existing["text"] != doc["text"]:
                    # Same title, different text: keep the longer version.
                    content_duplicates += 1
                    if len(doc["text"]) > len(existing["text"]):
                        collection[doc_id] = doc
            else:
                collection[doc_id] = doc
                id_to_title[doc_id] = title
                # Also register the base_id if it's the same (first occurrence)
                base_id = title_to_id(title)
                if base_id not in id_to_title:
                    id_to_title[base_id] = title

    if content_duplicates:
        logger.warning(
            "%d same-title content duplicates detected; kept longer version.",
            content_duplicates,
        )
    if collision_log:
        logger.warning(
            "%d title→doc_id collision(s) resolved with suffix IDs.",
            len(collision_log),
        )
    logger.info(
        "Built document collection: %d unique documents.", len(collection)
    )
    return collection


def save_document_collection(collection: dict[str, dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for doc in collection.values():
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    logger.info("Saved %d documents to %s", len(collection), path)


def load_document_collection(path: str | Path) -> dict[str, dict]:
    path = Path(path)
    collection = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line.strip())
            collection[doc["doc_id"]] = doc
    logger.info("Loaded %d documents from %s", len(collection), path)
    return collection


def save_samples(records: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    logger.info("Saved %d sample records to %s", len(records), path)


def load_samples(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Title-mention link extraction
# ---------------------------------------------------------------------------

def _build_title_pattern(title: str) -> "re.Pattern[str]":
    """
    Compile a word-boundary pattern for a title.

    Uses negative lookbehind/lookahead for \\w so that "Ed Wood" does not
    match inside "Edward Woodhouse".  Case-sensitive.
    """
    if not title or not title.strip():
        raise ValueError("Empty title")
    escaped = re.escape(title)
    return re.compile(r"(?<!\w)" + escaped + r"(?!\w)")


def _find_all_spans(pattern: "re.Pattern[str]", text: str) -> list[tuple[int, int]]:
    """Return all non-overlapping match spans for pattern in text."""
    return [m.span() for m in pattern.finditer(text)]


def extract_title_mentions(
    doc: dict,
    all_titles: set[str],
    title_to_docid: "dict[str, str] | None" = None,
) -> list[str]:
    """
    Find titles from the corpus that are mentioned in doc's text.

    ALGORITHM — span-suppression longest-match
    ------------------------------------------
    1. Sort all candidate titles longest-first (ties broken lexicographically,
       case-folded) for determinism.
    2. For each title (in that order), find every match span in the text.
    3. Only accept a match if none of its character positions are already
       covered by a longer title that was matched earlier.
    4. Record the matched title's doc_id and mark its spans as covered.

    This means that if the text contains "New York City" and both
    "New York City" and "New York" are corpus titles, "New York City" is
    matched first and its span is marked covered.  When "New York" is
    checked, its span falls entirely within the already-covered region and
    is suppressed.  "New York" does NOT receive a spurious link.

    Additional filters applied before pattern matching:
    - Titles whose stripped form is fewer than 3 characters are skipped.
    - Single-word titles whose lowercase form is in the common-word blocklist
      are skipped (e.g. "The", "In", "Of").
    - Self-links are skipped.
    - If two distinct titles sanitise to the same doc_id, only the first
      (longest) is added.

    Args:
        doc:            Document dict with 'doc_id', 'title', 'text'.
        all_titles:     Set of all titles in the corpus.
        title_to_docid: Optional mapping {title -> doc_id}.  If provided,
                        used to look up doc_ids (supporting safe/suffixed IDs).
                        If None, falls back to title_to_id(title).

    Returns a deterministic list of doc_ids (longest-matched first).
    This is NOT original Wikipedia hyperlinks; it is a verbatim heuristic.
    """
    text = doc["text"]
    own_id = doc["doc_id"]

    _COMMON_WORD_BLOCKLIST = frozenset({
        "the", "a", "an", "in", "of", "to", "for", "on", "at", "by",
        "it", "is", "as", "or", "and", "but", "not", "be", "do",
        "go", "if", "he", "she", "we", "they", "his", "her", "its",
        "one", "two", "new", "old", "big", "can", "may", "are", "was",
    })

    # Sort longest-first; equal-length titles sort lexicographically (case-folded)
    # for determinism.
    sorted_titles = sorted(all_titles, key=lambda t: (-len(t), t.lower()))

    # covered_chars tracks which character positions are already claimed by a
    # longer match.  Using a set of ints is O(span_length) per match but
    # corpus documents are short (< 1000 chars) so this is acceptable.
    covered_chars: set[int] = set()

    mentioned: list[str] = []
    seen_ids: set[str] = set()

    for title in sorted_titles:
        # Look up doc_id from the provided map, or fall back to title_to_id.
        if title_to_docid is not None:
            doc_id = title_to_docid.get(title, title_to_id(title))
        else:
            doc_id = title_to_id(title)

        if doc_id == own_id:
            continue
        if doc_id in seen_ids:
            continue
        stripped = title.strip()
        if len(stripped) < 3:
            continue
        if " " not in stripped and stripped.lower() in _COMMON_WORD_BLOCKLIST:
            continue
        try:
            pattern = _build_title_pattern(title)
        except ValueError:
            continue

        spans = _find_all_spans(pattern, text)
        accepted = False
        for start, end in spans:
            span_chars = set(range(start, end))
            if span_chars & covered_chars:
                # This span overlaps a previously accepted longer match — skip.
                continue
            # Accept this occurrence and mark all its character positions.
            covered_chars |= span_chars
            accepted = True

        if accepted:
            mentioned.append(doc_id)
            seen_ids.add(doc_id)

    return mentioned


def build_title_mention_links(collection: dict[str, dict]) -> dict[str, list[str]]:
    """
    Build a co-occurrence link map for the entire collection.

    Returns: { doc_id: [linked_doc_id, ...] }

    The output is deterministic: for a given collection, the same seed
    always produces the same link map because title iteration is sorted.

    This remains a verbatim title-mention heuristic — NOT original Wikipedia
    hyperlinks.  The x-okf-links-source and x-okf-links-note fields in every
    generated concept file document this explicitly.
    """
    all_titles = {doc["title"] for doc in collection.values()}
    # Build title→doc_id map from the actual collection (supports safe IDs).
    t2d = build_title_to_docid_map(collection)
    links: dict[str, list[str]] = {}
    for doc_id, doc in collection.items():
        links[doc_id] = extract_title_mentions(doc, all_titles, title_to_docid=t2d)
    total_links = sum(len(v) for v in links.values())
    logger.info(
        "Built title-mention link map: %d total links across %d documents.",
        total_links,
        len(collection),
    )
    return links
