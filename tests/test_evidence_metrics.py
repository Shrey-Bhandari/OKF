"""
Core tests for evidence_metrics.compute_sf_coverage.

These tests use the correct passage format: RAG passages have sent_start/sent_end,
OKF passages have sentence_count > 0.  No test expects artificially perfect
precision from missing sentence-count information.
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.evidence_metrics import compute_sf_coverage


def rag_passage(title, sent_start, sent_end):
    return {
        "title": title, "text": "...",
        "sent_start": sent_start, "sent_end": sent_end,
        "sentence_count": None,
    }


def okf_passage(title, sentence_count):
    return {
        "title": title, "text": "...",
        "sent_start": None, "sent_end": None,
        "sentence_count": sentence_count,
    }


class TestComputeSFCoverage:
    def test_perfect_recall_rag(self):
        """All gold SFs are covered by RAG chunks."""
        supporting_facts = [["Doc A", 0], ["Doc B", 1]]
        retrieved_titles = ["Doc A", "Doc B"]
        passages = [
            rag_passage("Doc A", 0, 2),
            rag_passage("Doc B", 0, 3),
        ]
        result = compute_sf_coverage(retrieved_titles, passages, supporting_facts)
        assert result["sf_recall"] == 1.0
        assert result["doc_recall"] == 1.0

    def test_perfect_recall_okf(self):
        """All gold SFs are covered by OKF document-level passages."""
        supporting_facts = [["Doc A", 0], ["Doc B", 1]]
        retrieved_titles = ["Doc A", "Doc B"]
        passages = [
            okf_passage("Doc A", 5),
            okf_passage("Doc B", 5),
        ]
        result = compute_sf_coverage(retrieved_titles, passages, supporting_facts)
        assert result["sf_recall"] == 1.0
        assert result["doc_recall"] == 1.0

    def test_no_retrieval(self):
        """Nothing retrieved → all zeros."""
        supporting_facts = [["Doc A", 0], ["Doc B", 1]]
        result = compute_sf_coverage([], [], supporting_facts)
        assert result["sf_recall"] == 0.0
        assert result["doc_recall"] == 0.0

    def test_partial_recall(self):
        """Only one of two gold docs retrieved."""
        supporting_facts = [["Doc A", 0], ["Doc B", 0]]
        retrieved_titles = ["Doc A"]
        passages = [rag_passage("Doc A", 0, 1)]
        result = compute_sf_coverage(retrieved_titles, passages, supporting_facts)
        assert result["doc_recall"] == 0.5

    def test_empty_supporting_facts(self):
        """No gold SFs → all zeros, no error."""
        result = compute_sf_coverage(["Doc A"], [rag_passage("Doc A", 0, 1)], [])
        assert result["sf_recall"] == 0.0

    def test_missing_sentence_count_raises(self):
        """
        A passage with no sent_start/sent_end and no sentence_count raises
        ValueError.  No silent precision inflation from gold-SF fallback.
        """
        passage = {
            "title": "Doc A", "text": "...",
            "sent_start": None, "sent_end": None,
            "sentence_count": None,
        }
        with pytest.raises(ValueError, match="no valid sentence boundary"):
            compute_sf_coverage(["Doc A"], [passage], [["Doc A", 0]])

    def test_sf_f1_computation(self):
        """F1 is harmonic mean of precision and recall."""
        supporting_facts = [["Doc A", 0], ["Doc B", 0]]
        retrieved_titles = ["Doc A"]
        # RAG chunk covers sent 0 and 1 of Doc A; gold is sent 0 (1 correct),
        # sent 1 is not gold (extra predicted).
        passages = [rag_passage("Doc A", 0, 2)]
        result = compute_sf_coverage(retrieved_titles, passages, supporting_facts)
        assert result["sf_recall"] == 0.5  # 1 of 2 gold SFs
        assert result["sf_precision"] < 1.0
        if result["sf_precision"] + result["sf_recall"] > 0:
            expected_f1 = (
                2 * result["sf_precision"] * result["sf_recall"]
                / (result["sf_precision"] + result["sf_recall"])
            )
            assert abs(result["sf_f1"] - expected_f1) < 1e-9


# ---------------------------------------------------------------------------
# New tests for FIX 4
# ---------------------------------------------------------------------------

class TestSentBoundaryValidation:
    def test_negative_sent_start_raises(self):
        passage = {
            "title": "Doc A", "text": "...",
            "sent_start": -1, "sent_end": 2,
            "sentence_count": None,
        }
        with pytest.raises(ValueError, match="sent_start=-1 is negative"):
            compute_sf_coverage(["Doc A"], [passage], [["Doc A", 0]])

    def test_sent_end_equal_sent_start_raises(self):
        passage = {
            "title": "Doc A", "text": "...",
            "sent_start": 2, "sent_end": 2,
            "sentence_count": None,
        }
        with pytest.raises(ValueError, match="sent_end=2 <= sent_start=2"):
            compute_sf_coverage(["Doc A"], [passage], [["Doc A", 0]])

    def test_sent_end_less_than_sent_start_raises(self):
        passage = {
            "title": "Doc A", "text": "...",
            "sent_start": 3, "sent_end": 1,
            "sentence_count": None,
        }
        with pytest.raises(ValueError, match="sent_end=1 <= sent_start=3"):
            compute_sf_coverage(["Doc A"], [passage], [["Doc A", 0]])

    def test_valid_boundaries_do_not_raise(self):
        passage = {
            "title": "Doc A", "text": "...",
            "sent_start": 0, "sent_end": 3,
            "sentence_count": None,
        }
        # Should not raise
        result = compute_sf_coverage(["Doc A"], [passage], [["Doc A", 1]])
        assert result["sf_recall"] == 1.0


class TestGoldDeduplication:
    def test_duplicate_gold_sfs_not_double_counted(self):
        """If the same (title, idx) appears twice in gold, it counts once."""
        # gold has the same SF twice — set semantics deduplicates it
        supporting_facts = [["Doc A", 0], ["Doc A", 0]]
        passage = {
            "title": "Doc A", "text": "...",
            "sent_start": 0, "sent_end": 1,
            "sentence_count": None,
        }
        result = compute_sf_coverage(["Doc A"], [passage], supporting_facts)
        # sf_total should be 1 (deduplicated), sf_retrieved = 1
        assert result["sf_total"] == 1
        assert result["sf_retrieved"] == 1
        assert result["sf_recall"] == 1.0
