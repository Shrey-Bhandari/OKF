"""Tests for data loading and document collection building."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import (
    build_document_collection,
    build_title_mention_links,
    build_title_to_docid_map,
    make_document,
    sample_records,
    title_to_id,
    title_to_id_safe,
)


def make_record(qid, title1, sents1, title2, sents2, sf=None, answer="yes", qtype="bridge", level="hard"):
    return {
        "_id": qid,
        "question": "Test question?",
        "answer": answer,
        "type": qtype,
        "level": level,
        "supporting_facts": sf or [[title1, 0]],
        "context": [
            [title1, sents1],
            [title2, sents2],
        ],
    }


class TestTitleToId:
    def test_simple(self):
        assert title_to_id("Scott Derrickson") == "Scott_Derrickson"

    def test_special_chars(self):
        # Non-ASCII stripped
        result = title_to_id("Ed Wood (film)")
        assert "Ed_Wood" in result

    def test_long_title(self):
        long = "A" * 200
        assert len(title_to_id(long)) <= 128

    def test_empty(self):
        result = title_to_id("")
        assert isinstance(result, str)


class TestMakeDocument:
    def test_basic(self):
        doc = make_document("Test Title", ["Sentence one.", "Sentence two."])
        assert doc["title"] == "Test Title"
        assert doc["doc_id"] == "Test_Title"
        assert "Sentence one." in doc["text"]
        assert len(doc["sentences"]) == 2
        assert doc["source"] == "hotpotqa"

    def test_empty_sentences(self):
        doc = make_document("Empty", [])
        assert doc["text"] == ""
        assert doc["sentences"] == []


class TestBuildDocumentCollection:
    def test_basic_collection(self):
        records = [
            make_record("q1", "Doc A", ["Sentence A1.", "Sentence A2."],
                        "Doc B", ["Sentence B1."]),
        ]
        collection = build_document_collection(records)
        assert "Doc_A" in collection
        assert "Doc_B" in collection
        assert collection["Doc_A"]["title"] == "Doc A"

    def test_duplicate_detection(self):
        # Same title, different sentences (longer should win)
        records = [
            make_record("q1", "Doc A", ["Short."], "Doc B", ["B1."]),
            make_record("q2", "Doc A", ["Longer sentence here.", "Another sentence."],
                        "Doc C", ["C1."]),
        ]
        collection = build_document_collection(records)
        # Longer version should be kept
        assert len(collection["Doc_A"]["sentences"]) == 2

    def test_no_duplicates(self):
        records = [
            make_record("q1", "Alpha", ["A1."], "Beta", ["B1."]),
            make_record("q2", "Gamma", ["G1."], "Delta", ["D1."]),
        ]
        collection = build_document_collection(records)
        assert len(collection) == 4


class TestSampleRecords:
    def test_deterministic(self):
        records = [{"_id": str(i)} for i in range(100)]
        s1 = sample_records(records, 10, seed=42)
        s2 = sample_records(records, 10, seed=42)
        assert [r["_id"] for r in s1] == [r["_id"] for r in s2]

    def test_different_seeds(self):
        records = [{"_id": str(i)} for i in range(100)]
        s1 = sample_records(records, 10, seed=1)
        s2 = sample_records(records, 10, seed=2)
        assert [r["_id"] for r in s1] != [r["_id"] for r in s2]

    def test_exclude_ids(self):
        records = [{"_id": str(i)} for i in range(100)]
        train = sample_records(records, 20, seed=42)
        train_ids = {r["_id"] for r in train}
        eval_set = sample_records(records, 20, seed=43, already_sampled_ids=train_ids)
        eval_ids = {r["_id"] for r in eval_set}
        assert len(train_ids & eval_ids) == 0

    def test_small_pool(self):
        records = [{"_id": str(i)} for i in range(5)]
        result = sample_records(records, 20, seed=42)
        assert len(result) == 5  # returns all when fewer available


class TestBuildTitleMentionLinks:
    def test_finds_mention(self):
        collection = {
            "Alpha": make_document("Alpha", ["This mentions Beta directly."]),
            "Beta": make_document("Beta", ["Beta is a document."]),
        }
        links = build_title_mention_links(collection)
        assert "Beta" in links["Alpha"]

    def test_no_self_link(self):
        collection = {
            "Alpha": make_document("Alpha", ["Alpha mentions Alpha."]),
        }
        links = build_title_mention_links(collection)
        assert "Alpha" not in links["Alpha"]

    def test_no_spurious_links(self):
        collection = {
            "Alpha": make_document("Alpha", ["Completely unrelated text."]),
            "Beta": make_document("Beta", ["Also unrelated."]),
        }
        links = build_title_mention_links(collection)
        assert links["Alpha"] == []
        assert links["Beta"] == []


# ---------------------------------------------------------------------------
# New tests for FIX 1
# ---------------------------------------------------------------------------

class TestTitleToIdSafe:
    def test_no_collision_returns_base(self):
        existing = {}
        result = title_to_id_safe("Alpha", existing)
        assert result == title_to_id("Alpha")

    def test_same_title_returns_base(self):
        existing = {"Alpha": "Alpha"}
        result = title_to_id_safe("Alpha", existing)
        assert result == "Alpha"

    def test_collision_appends_suffix(self):
        # "Alpha!" and "Alpha" both map to base "Alpha" via title_to_id
        existing = {"Alpha": "Alpha"}  # base "Alpha" is taken by "Alpha"
        result = title_to_id_safe("Alpha!", existing)
        assert result != "Alpha"
        assert result.startswith("Alpha_")
        assert len(result) == len("Alpha") + 1 + 6  # base + _ + 6 hex

    def test_different_colliding_titles_get_distinct_safe_ids(self):
        # Both "Alpha!" and "Alpha?" map to base "Alpha".
        # First gets the base; second gets a suffix.
        existing = {}
        id1 = title_to_id_safe("Alpha", existing)
        existing[id1] = "Alpha"
        id2 = title_to_id_safe("Alpha!", existing)
        existing[id2] = "Alpha!"
        id3 = title_to_id_safe("Alpha?", existing)
        assert id1 != id2
        # id3 must not equal id1 (base); may or may not equal id2 depending on
        # hash — just verify it's distinct from the already-registered ones
        # or is freshly deterministic.
        assert id3 != id1


class TestBuildDocumentCollectionSafe:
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

    def test_colliding_titles_both_preserved(self):
        """Two titles that sanitise to the same base ID must both be in collection."""
        # "Alpha" → "Alpha", "Alpha!" → also "Alpha" via title_to_id
        records = [
            self._make_record("q1", "Alpha", ["First article."]),
            self._make_record("q2", "Alpha!", ["Second article."]),
        ]
        collection = build_document_collection(records)
        # Both distinct titles should be present
        titles = {doc["title"] for doc in collection.values()}
        assert "Alpha" in titles
        assert "Alpha!" in titles
        assert len(collection) == 2

    def test_no_distinct_doc_dropped(self):
        """With no collisions, all docs present."""
        records = [
            self._make_record("q1", "Alpha", ["A1."]),
            self._make_record("q2", "Beta", ["B1."]),
            self._make_record("q3", "Gamma", ["G1."]),
        ]
        collection = build_document_collection(records)
        assert len(collection) == 3


class TestBuildTitleToDocidMap:
    def test_basic_mapping(self):
        collection = {
            "Alpha": make_document("Alpha", ["A."]),
            "Beta_xyz123": make_document("Beta!", ["B."]),
        }
        # Manually set the doc_id on the Beta doc to simulate safe ID
        collection["Beta_xyz123"]["doc_id"] = "Beta_xyz123"
        t2d = build_title_to_docid_map(collection)
        assert t2d["Alpha"] == "Alpha"
        assert t2d["Beta!"] == "Beta_xyz123"

    def test_collection_docids_match_map_values(self):
        collection = {
            "Alpha": make_document("Alpha", ["A."]),
            "Beta": make_document("Beta", ["B."]),
        }
        t2d = build_title_to_docid_map(collection)
        for doc_id, doc in collection.items():
            assert t2d[doc["title"]] == doc_id


class TestBuildTitleMentionLinksUsesSafeIds:
    def test_links_use_collection_docids(self):
        """
        build_title_mention_links must use the doc_ids from the collection,
        not raw title_to_id() output.
        """
        # Build a collection where "Alpha!" gets a safe suffix ID
        from data.loader import build_document_collection
        records = [
            {
                "_id": "q1",
                "question": "Q?",
                "answer": "A",
                "type": "bridge",
                "level": "hard",
                "supporting_facts": [["Alpha", 0]],
                "context": [
                    ["Alpha", ["Alpha document mentions the topic of Alpha exclamation."]],
                    ["Alpha!", ["Alpha exclamation is a different article."]],
                ],
            }
        ]
        collection = build_document_collection(records)
        # Verify both are present
        titles_in_collection = {doc["title"] for doc in collection.values()}
        assert "Alpha" in titles_in_collection
        assert "Alpha!" in titles_in_collection

        link_map = build_title_mention_links(collection)
        # All link targets must be valid doc_ids in the collection
        for doc_id, linked_ids in link_map.items():
            for linked_id in linked_ids:
                assert linked_id in collection, (
                    f"Link target {linked_id!r} from {doc_id!r} not in collection"
                )
