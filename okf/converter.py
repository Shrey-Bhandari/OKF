"""
OKF Concept File Converter
==========================

Converts HotpotQA source documents into OKF v0.3-compliant concept files.

Specification reference:
  https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
  (open-knowledge-format/open-knowledge-format, v0.3)

Each concept file is a UTF-8 Markdown file with:
  - YAML frontmatter (§4.1):
      type        REQUIRED — "Wikipedia Article Excerpt"
      title       display name
      description one-sentence summary (first sentence of article).
                  "Excerpt from Wikipedia article as distributed in HotpotQA."
      resource    canonical URI (Wikipedia URL derived from title, URL-encoded)
      tags        ["hotpotqa", question type if available]
      generated   provenance record (timestamp from SOURCE_TIMESTAMP env-var
                  for reproducibility, or current UTC time)
      sources     source entry pointing back to the original corpus
  - Markdown body:
      Original sentences, numbered to preserve sentence boundaries.
      Internal links to other concept files (§6.1) for every title mention
      detected in the text.

IMPORTANT LIMITATION (documented explicitly):
  HotpotQA distributes plain-text context paragraphs.  Original Wikipedia
  hyperlinks are NOT present.  The only structural links we can produce are
  verbatim title-mention links — places where another article's title appears
  word-for-word in a sentence.  This is a dataset limitation, not an OKF
  limitation.  We document this in every concept file via an x-okf-links-note
  extension key (§4.1 permits extension keys).

We do NOT invent links, synthesise relationships, or use LLM-generated
associations.  Every link in a concept file corresponds to a verbatim
occurrence of another document's title in the source text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import unicodedata
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

GENERATED_BY = "converter/hotpotqa-okf-v0.3"
# TIMESTAMP POLICY: if the SOURCE_TIMESTAMP environment variable is set, use it
# for reproducibility (e.g. in CI or deterministic builds).  Otherwise use the
# current UTC time.  This allows bit-exact regeneration when needed.
OKF_VERSION = "0.3"
CONCEPT_TYPE = "Wikipedia Article Excerpt"


def _get_generated_at() -> str:
    """
    Return the generation timestamp as an RFC 3339 string.

    If the SOURCE_TIMESTAMP environment variable is set, use it verbatim
    (for reproducible/deterministic builds).  Otherwise use the current UTC
    time formatted as RFC 3339.
    """
    ts = os.environ.get("SOURCE_TIMESTAMP")
    if ts:
        return ts
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def title_to_filename(title: str) -> str:
    """Convert a Wikipedia title to a safe filename (without .md)."""
    s = unicodedata.normalize("NFKD", title)
    s = re.sub(r"[^\w\s-]", "", s, flags=re.ASCII)
    s = re.sub(r"[\s]+", "_", s.strip())
    return s[:128]


def title_to_filename_safe(title: str, existing_filenames: set[str]) -> str:
    """
    Return a collision-free filename stem (without .md) for title.

    Calls title_to_filename(title) as the base.  If that base name is already
    in existing_filenames, appends a 6-hex SHA-256 suffix derived from the
    full title.  Also refuses to return reserved names ('index', 'log').

    Args:
        title:              The Wikipedia article title.
        existing_filenames: Set of already-assigned filename stems.
                            NOT mutated here; callers must update it.

    Returns:
        A filename stem guaranteed not to collide with any entry in
        existing_filenames, and not equal to a reserved name.
    """
    _RESERVED = {"index", "log"}
    base = title_to_filename(title)
    candidate = base

    # Check reserved names first
    if candidate.lower() in _RESERVED:
        logger.warning(
            "Title %r maps to reserved filename %r — appending suffix.", title, candidate
        )
        suffix = hashlib.sha256(title.encode("utf-8")).hexdigest()[:6]
        candidate = f"{base}_{suffix}"

    if candidate in existing_filenames:
        suffix = hashlib.sha256(title.encode("utf-8")).hexdigest()[:6]
        candidate = f"{base}_{suffix}"
        if candidate in existing_filenames:
            # Still collides (extremely unlikely) — use full 16-char hash
            candidate = f"{base}_{hashlib.sha256(title.encode()).hexdigest()[:16]}"

    return candidate


def title_to_wiki_url(title: str) -> str:
    """Approximate Wikipedia URL from title (no network call).

    Uses urllib.parse.quote to handle Unicode and reserved characters correctly.
    """
    slug = urllib.parse.quote(title, safe="")
    return f"https://en.wikipedia.org/wiki/{slug}"


def build_frontmatter(
    doc: dict,
    links: list[str],
    all_title_map: dict[str, str],  # doc_id -> title
) -> dict[str, Any]:
    """Build the YAML frontmatter dict for a concept."""
    description = "Excerpt from Wikipedia article as distributed in HotpotQA."
    if doc.get("sentences"):
        description = doc["sentences"][0][:200]

    fm: dict[str, Any] = {
        "type": CONCEPT_TYPE,
        "title": doc["title"],
        "description": description,
        "resource": title_to_wiki_url(doc["title"]),
        "tags": ["hotpotqa", "wikipedia"],
        "generated": {
            "by": GENERATED_BY,
            "at": _get_generated_at(),
        },
        "sources": [
            {
                "id": "hotpotqa-corpus",
                "resource": "hotpotqa/distractor_v1",
                "title": "HotpotQA distractor-setting corpus",
                "author": "team:hotpotqa",
            }
        ],
        "x-okf-links-source": "title-mention",
        "x-okf-links-note": (
            "Links below are derived from verbatim occurrences of other article "
            "titles in this document's text.  Original Wikipedia hyperlinks are "
            "absent from the HotpotQA corpus distribution."
        ),
    }

    if links:
        # Store linked doc_ids for later use by the retrieval system
        fm["x-okf-linked-concepts"] = links

    return fm


def render_frontmatter(fm: dict[str, Any]) -> str:
    """Serialise frontmatter dict to a YAML block."""
    return yaml.dump(
        fm,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
    )


def render_body(doc: dict, links: list[str], all_title_map: dict[str, str]) -> str:
    """
    Render the Markdown body.

    Uses span-based replacement so that inserting a Markdown link for a longer
    title (e.g. "New York City") does not corrupt subsequent replacement of a
    shorter overlapping title (e.g. "New York").

    For each sentence:
    1. Find all match spans for all linked titles, sorted by start position.
    2. Walk the spans left-to-right; skip any span that overlaps an already-
       consumed region.
    3. Build the output string by interleaving unmatched text with Markdown
       link syntax.

    Preserves original text exactly except for the insertion of link markup.
    """
    sentences = doc.get("sentences", [])
    if not sentences:
        return ""

    # Build a lookup: title string -> (relative .md filename, compiled pattern)
    title_entries: list[tuple[str, str, "re.Pattern[str]"]] = []
    for doc_id in links:
        title = all_title_map.get(doc_id)
        if not title:
            continue
        filename = title_to_filename(title) + ".md"
        # Escape \ and ] in the title label for valid Markdown link syntax.
        escaped_label = title.replace("\\", "\\\\").replace("]", "\\]")
        try:
            pattern = re.compile(r"(?<!\w)" + re.escape(title) + r"(?!\w)")
        except re.error:
            continue
        title_entries.append((title, escaped_label, filename, pattern))

    lines = []
    for i, sent in enumerate(sentences):
        if not title_entries:
            lines.append(f"{i + 1}. {sent}")
            continue

        # Collect all candidate spans from all patterns.
        # Each span carries (start, end, escaped_label, filename).
        all_spans: list[tuple[int, int, str, str]] = []
        for title, escaped_label, filename, pattern in title_entries:
            for m in pattern.finditer(sent):
                all_spans.append((m.start(), m.end(), escaped_label, filename))

        if not all_spans:
            lines.append(f"{i + 1}. {sent}")
            continue

        # Sort by start position, then prefer longer spans on ties.
        all_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))

        # Walk spans left-to-right, skipping any that overlap a consumed region.
        output_parts: list[str] = []
        cursor = 0
        consumed_end = -1

        for start, end, escaped_label, filename in all_spans:
            if start < consumed_end:
                # Overlaps an already-consumed region — skip.
                continue
            # Emit text between cursor and this match.
            output_parts.append(sent[cursor:start])
            # Emit the Markdown link (title label is already escaped).
            output_parts.append(f"[{escaped_label}]({filename})")
            cursor = end
            consumed_end = end

        # Emit any remaining text after the last match.
        output_parts.append(sent[cursor:])
        lines.append(f"{i + 1}. {''.join(output_parts)}")

    return "# Content\n\n" + "\n".join(lines) + "\n"


def convert_document_to_concept(
    doc: dict,
    links: list[str],
    all_title_map: dict[str, str],
) -> str:
    """
    Convert a single document to a full OKF concept file string.
    Returns the complete file content (frontmatter + body).
    """
    fm = build_frontmatter(doc, links, all_title_map)
    fm_text = render_frontmatter(fm)
    body = render_body(doc, links, all_title_map)
    return f"---\n{fm_text}---\n\n{body}"


def convert_collection(
    collection: dict[str, dict],
    link_map: dict[str, list[str]],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """
    Convert an entire document collection to OKF concept files.

    Args:
        collection:  doc_id -> document dict
        link_map:    doc_id -> list of linked doc_ids
        output_dir:  directory to write .md files into
        overwrite:   re-write existing files if True

    Returns:
        Mapping of doc_id -> Path of written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build reverse map: doc_id -> title
    all_title_map = {doc_id: doc["title"] for doc_id, doc in collection.items()}

    written: dict[str, Path] = {}
    skipped = 0
    # Track assigned filename stems to detect and avoid collisions.
    assigned_stems: set[str] = set()
    # Reserved stems that must never be used for concept files.
    _RESERVED_STEMS = {"index", "log"}

    for doc_id, doc in collection.items():
        stem = title_to_filename_safe(doc["title"], assigned_stems)
        filename = stem + ".md"
        filepath = output_dir / filename

        # Double-check reserved names (title_to_filename_safe already handles these,
        # but be explicit in case of edge cases).
        if stem.lower() in _RESERVED_STEMS:
            logger.warning(
                "Skipping doc_id=%r: filename stem %r is reserved.", doc_id, stem
            )
            continue

        assigned_stems.add(stem)

        if filepath.exists() and not overwrite:
            skipped += 1
            written[doc_id] = filepath
            continue

        links = link_map.get(doc_id, [])
        content = convert_document_to_concept(doc, links, all_title_map)

        filepath.write_text(content, encoding="utf-8")
        written[doc_id] = filepath

    logger.info(
        "Converted %d documents to OKF concepts (%d skipped — already exist).",
        len(written) - skipped,
        skipped,
    )
    return written


def bundle_manifest_hash(
    collection: dict[str, dict],
    link_map: dict[str, list[str]],
) -> str:
    """
    Compute a deterministic SHA-256 hash of the collection content and link map.

    The hash covers:
    - Every doc_id, its full text, its sentence list, and its links
      (content-sensitive, including sentence boundaries).
    - Every link_map entry (sorted for determinism).

    Returns a 16-character hex prefix sufficient for cache validation.
    """
    items = []
    for doc_id in sorted(collection):
        doc = collection[doc_id]
        links = sorted(link_map.get(doc_id, []))
        items.append((doc_id, doc["text"], doc.get("sentences", []), links))
    raw = json.dumps(items, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


BUNDLE_MANIFEST_FILENAME = "_bundle_manifest.json"


def read_bundle_manifest(bundle_dir: str | Path) -> dict:
    """Read the stored bundle manifest, or return {} if absent or unreadable."""
    p = Path(bundle_dir) / BUNDLE_MANIFEST_FILENAME
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_bundle_manifest(
    bundle_dir: str | Path,
    collection: dict[str, dict],
    link_map: dict[str, list[str]],
) -> None:
    """Write a bundle manifest recording the collection+link hash."""
    p = Path(bundle_dir) / BUNDLE_MANIFEST_FILENAME
    manifest = {"content_hash": bundle_manifest_hash(collection, link_map)}
    p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.debug("Bundle manifest written to %s (hash=%s)", p, manifest["content_hash"])


def bundle_is_current(
    bundle_dir: str | Path,
    collection: dict[str, dict],
    link_map: dict[str, list[str]],
) -> bool:
    """Return True if the bundle directory matches the current collection+links."""
    stored = read_bundle_manifest(bundle_dir)
    if not stored:
        return False
    expected = bundle_manifest_hash(collection, link_map)
    return stored.get("content_hash") == expected


def write_bundle_index(
    collection: dict[str, dict],
    output_dir: str | Path,
) -> Path:
    """
    Write bundle-root index.md (§8) with bundle metadata.
    Lists all concept files grouped alphabetically.
    """
    output_dir = Path(output_dir)
    index_path = output_dir / "index.md"

    fm: dict[str, Any] = {
        "okf_version": OKF_VERSION,
        "title": "HotpotQA Wikipedia Article Bundle",
        "description": (
            "OKF bundle of Wikipedia article excerpts from the HotpotQA dataset, "
            "converted for multi-hop retrieval research."
        ),
        "generated": {
            "by": GENERATED_BY,
            "at": _get_generated_at(),
        },
        "x-dataset": "HotpotQA",
        "x-okf-links-note": (
            "Structural links are derived from verbatim title mentions only. "
            "Original Wikipedia hyperlinks are absent from the distributed dataset."
        ),
    }

    fm_text = yaml.dump(fm, default_flow_style=False, allow_unicode=True, sort_keys=False)
    titles = sorted(doc["title"] for doc in collection.values())

    lines = [f"---\n{fm_text}---\n", "# HotpotQA OKF Bundle\n"]
    lines.append(
        "This bundle contains Wikipedia article excerpts from HotpotQA.\n"
        "Each concept file represents one article context paragraph.\n\n"
        "## Articles\n"
    )
    for title in titles:
        doc_id = title_to_filename(title)
        lines.append(f"* [{title}]({doc_id}.md)")

    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Written bundle index to %s", index_path)
    return index_path
