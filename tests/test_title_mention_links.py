"""
Tests for title-mention link extraction (data/loader.py).

Key correctness requirements verified here:
- Word-boundary matching prevents "Ed Wood" matching inside "Edward Woodhouse".
- Span-suppression: "New York" is NOT linked when the text says "New York City"
  and both are corpus titles.
- Short title filter and common-word blocklist.
- Self-link prevention.
- Deterministic output.
- Title collision detection (two distinct titles → same doc_id).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import (
    _build_title_pattern,
    _find_all_spans,
    build_document_collection,
    build_title_mention_links,
    extract_title_mentions,
    make_document,
    title_to_id,
)


# ---------------------------------------------------------------------------
# _build_title_pattern — boundary behaviour
# ---------------------------------------------------------------------------

class TestBuildTitlePattern:
    def test_matches_whole_title(self):
        p = _build_title_pattern("Ed Wood")
        assert p.search("Ed Wood is a film.")

    def test_no_match_inside_longer_word(self):
        p = _build_title_pattern("Ed Wood")
        assert not p.search("Edward Woodhouse directed.")

    def test_matches_at_start(self):
        assert _build_title_pattern("Alpha").search("Alpha is first.")

    def test_matches_at_end(self):
        assert _build_title_pattern("Alpha").search("The first letter is Alpha")

    def test_matches_surrounded_by_punctuation(self):
        assert _build_title_pattern("Alpha").search("See (Alpha) for details.")

    def test_case_sensitive_no_match(self):
        assert not _build_title_pattern("Alpha").search("the alpha particle")

    def test_empty_title_raises(self):
        with pytest.raises(ValueError):
            _build_title_pattern("")

    def test_multi_word_title(self):
        assert _build_title_pattern("New York City").search("She lives in New York City today.")


# ---------------------------------------------------------------------------
# _find_all_spans
# ---------------------------------------------------------------------------

class TestFindAllSpans:
    def test_single_match(self):
        p = _build_title_pattern("Alpha")
        spans = _find_all_spans(p, "Alpha is here.")
        assert len(spans) == 1
        assert spans[0] == (0, 5)

    def test_multiple_matches(self):
        p = _build_title_pattern("cat")
        spans = _find_all_spans(p, "The cat sat by the cat.")
        assert len(spans) == 2

    def test_no_match(self):
        p = _build_title_pattern("Zeta")
        assert _find_all_spans(p, "Nothing here.") == []


# ---------------------------------------------------------------------------
# extract_title_mentions — span-suppression for overlapping titles
# ---------------------------------------------------------------------------

class TestSpanSuppression:
    def test_new_york_city_suppresses_new_york(self):
        """
        'New York City' and 'New York' are both corpus titles.
        Text says 'New York City' — only 'New York City' should be linked.
        'New York' must NOT receive a spurious link because its span is
        entirely covered by the longer match.
        """
        doc = make_document("Source", ["She visited New York City last year."])
        all_titles = {"Source", "New York City", "New York"}
        result = extract_title_mentions(doc, all_titles)

        nyc_id = title_to_id("New York City")
        ny_id = title_to_id("New York")

        assert nyc_id in result, "New York City should be linked"
        assert ny_id not in result, "New York must not be linked (span suppressed)"

    def test_standalone_new_york_is_linked(self):
        """When only 'New York' appears (not 'New York City'), it is linked."""
        doc = make_document("Source", ["He went to New York yesterday."])
        all_titles = {"Source", "New York City", "New York"}
        result = extract_title_mentions(doc, all_titles)

        ny_id = title_to_id("New York")
        nyc_id = title_to_id("New York City")

        assert ny_id in result
        assert nyc_id not in result

    def test_both_titles_in_different_sentences(self):
        """
        'New York City' in sent 0, standalone 'New York' in sent 1.
        Both should be linked because the second occurrence is not covered.
        """
        doc = make_document("Source", [
            "She visited New York City last year.",
            "He also went to New York on business.",
        ])
        all_titles = {"Source", "New York City", "New York"}
        result = extract_title_mentions(doc, all_titles)

        nyc_id = title_to_id("New York City")
        ny_id = title_to_id("New York")

        assert nyc_id in result
        assert ny_id in result

    def test_no_duplicate_doc_ids(self):
        """Result must never contain duplicate doc_ids."""
        doc = make_document("Source", ["New York City and New York are related."])
        all_titles = {"Source", "New York City", "New York"}
        result = extract_title_mentions(doc, all_titles)
        assert len(result) == len(set(result))


# ---------------------------------------------------------------------------
# Other extract_title_mentions behaviours
# ---------------------------------------------------------------------------

class TestExtractTitleMentions:
    def test_basic_match(self):
        doc = make_document("Source", ["He admired Ed Wood greatly."])
        result = extract_title_mentions(doc, {"Source", "Ed Wood", "Other"})
        assert title_to_id("Ed Wood") in result

    def test_no_self_link(self):
        doc = make_document("Alpha", ["Alpha mentions Alpha."])
        result = extract_title_mentions(doc, {"Alpha", "Beta"})
        assert title_to_id("Alpha") not in result

    def test_false_match_prevented_by_boundary(self):
        doc = make_document("Source", ["Edward Woodhouse was a person."])
        result = extract_title_mentions(doc, {"Source", "Ed Wood"})
        assert title_to_id("Ed Wood") not in result

    def test_short_title_skipped(self):
        doc = make_document("Source", ["He went to LA yesterday."])
        result = extract_title_mentions(doc, {"Source", "LA"})
        assert title_to_id("LA") not in result

    def test_common_word_blocklist(self):
        doc = make_document("Source", ["The city is in New South Wales."])
        result = extract_title_mentions(doc, {"Source", "The", "In"})
        assert title_to_id("The") not in result
        assert title_to_id("In") not in result

    def test_case_sensitive_no_false_match(self):
        doc = make_document("Source", ["The alpha particle is small."])
        result = extract_title_mentions(doc, {"Source", "Alpha"})
        assert title_to_id("Alpha") not in result

    def test_case_sensitive_exact_match(self):
        doc = make_document("Source", ["Alpha is the first letter."])
        result = extract_title_mentions(doc, {"Source", "Alpha"})
        assert title_to_id("Alpha") in result

    def test_multiple_titles_matched(self):
        doc = make_document("Source", ["Alpha and Beta are both important."])
        result = extract_title_mentions(doc, {"Source", "Alpha", "Beta"})
        assert title_to_id("Alpha") in result
        assert title_to_id("Beta") in result

    def test_no_spurious_links(self):
        doc = make_document("Source", ["This text mentions nothing related."])
        result = extract_title_mentions(doc, {"Source", "Alpha", "Beta"})
        assert result == []


# ---------------------------------------------------------------------------
# build_title_mention_links — determinism
# ---------------------------------------------------------------------------

class TestBuildTitleMentionLinks:
    def test_deterministic_output(self):
        collection = {
            "Alpha": make_document("Alpha", ["Alpha mentions Beta here."]),
            "Beta": make_document("Beta", ["Beta is standalone."]),
            "Gamma": make_document("Gamma", ["Gamma mentions Alpha."])
        }
        assert build_title_mention_links(collection) == build_title_mention_links(collection)

    def test_no_self_links_in_collection(self):
        collection = {"Alpha": make_document("Alpha", ["Alpha mentions Alpha itself."])}
        links = build_title_mention_links(collection)
        assert title_to_id("Alpha") not in links.get("Alpha", [])

    def test_bidirectional_links(self):
        collection = {
            "Alpha": make_document("Alpha", ["Alpha is related to Beta."]),
            "Beta": make_document("Beta", ["Beta is related to Alpha."]),
        }
        links = build_title_mention_links(collection)
        assert title_to_id("Beta") in links.get("Alpha", [])
        assert title_to_id("Alpha") in links.get("Beta", [])

    def test_isolated_document_no_links(self):
        collection = {
            "Alpha": make_document("Alpha", ["Alpha has no connections."]),
            "Beta": make_document("Beta", ["Beta has no connections either."]),
        }
        links = build_title_mention_links(collection)
        assert links.get("Alpha", []) == []
        assert links.get("Beta", []) == []


# ---------------------------------------------------------------------------
# build_document_collection — collision detection
# ---------------------------------------------------------------------------

class TestTitleCollisionDetection:
    def _make_record(self, qid, title, sents):
        return {
            "_id": qid,
            "question": "Q?",
            "answer": "A",
            "type": "bridge",
            "level": "hard",
            "supporting_facts": [[title, 0]],
            "context": [[title, sents]],
        }

    def test_same_title_different_text_keeps_longer(self):
        """Same title, different sentences: longer version is kept."""
        records = [
            self._make_record("q1", "Alpha", ["Short."]),
            self._make_record("q2", "Alpha", ["Longer sentence here.", "More."]),
        ]
        collection = build_document_collection(records)
        assert len(collection["Alpha"]["sentences"]) == 2

    def test_distinct_titles_collision_keeps_first(self):
        """
        Two titles that sanitise to the same doc_id — only the first is kept,
        and a warning is logged.
        """
        # title_to_id strips non-ASCII, so "Alpha!" and "Alpha" both → "Alpha"
        records = [
            self._make_record("q1", "Alpha", ["First article."]),
            self._make_record("q2", "Alpha!", ["Second article."]),
        ]
        collection = build_document_collection(records)
        # Only one entry for doc_id "Alpha"
        assert collection["Alpha"]["title"] == "Alpha"  # first wins
        assert "Second article." not in collection["Alpha"]["text"]

    def test_no_collision_when_titles_are_distinct(self):
        records = [
            self._make_record("q1", "Alpha", ["A1."]),
            self._make_record("q2", "Beta", ["B1."]),
        ]
        collection = build_document_collection(records)
        assert len(collection) == 2
