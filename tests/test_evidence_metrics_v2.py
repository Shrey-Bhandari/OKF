"""
Extended tests for evidence_metrics.py covering the corrected evaluation model.

Key correctness requirements verified here:
- OKF document-level retrieval counts ALL sentences as predicted, not gold-only.
- Missing/zero sentence_count raises ValueError — no silent precision inflation.
- RAG chunk sentence boundaries are used correctly.
- Both systems score against the same gold supporting facts.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.evidence_metrics import (
    aggregate_evidence_metrics,
    compute_sf_coverage,
    passages_from_nav_steps,
    passages_from_rag_hits_typed,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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


def bad_passage(title):
    """A passage with no sentence information at all."""
    return {
        "title": title, "text": "...",
        "sent_start": None, "sent_end": None,
        "sentence_count": None,
    }


# ---------------------------------------------------------------------------
# OKF document-level precision is correctly lower than 1.0
# ---------------------------------------------------------------------------

class TestOKFDocumentLevelPrecision:
    def test_precision_penalised_for_non_gold_sentences(self):
        """10-sentence doc, 1 gold SF → precision = 1/10."""
        result = compute_sf_coverage(
            ["Doc A"],
            [okf_passage("Doc A", sentence_count=10)],
            [["Doc A", 2]],
        )
        assert result["sf_recall"] == 1.0
        assert abs(result["sf_precision"] - 0.1) < 1e-9
        assert result["sf_predicted"] == 10

    def test_two_gold_sfs_in_ten_sentence_doc(self):
        """precision = 2/10."""
        result = compute_sf_coverage(
            ["Doc A"],
            [okf_passage("Doc A", sentence_count=10)],
            [["Doc A", 1], ["Doc A", 5]],
        )
        assert result["sf_recall"] == 1.0
        assert abs(result["sf_precision"] - 0.2) < 1e-9

    def test_retrieved_doc_with_no_gold_sfs(self):
        """Wrong doc retrieved → recall=0, precision=0, but 5 predicted."""
        result = compute_sf_coverage(
            ["Doc A"],
            [okf_passage("Doc A", sentence_count=5)],
            [["Doc B", 0]],
        )
        assert result["sf_recall"] == 0.0
        assert result["sf_precision"] == 0.0
        assert result["doc_recall"] == 0.0
        assert result["sf_predicted"] == 5

    def test_multiple_supporting_docs(self):
        """Doc A: 8 sents, Doc B: 6 sents, 1 gold SF each → precision = 2/14."""
        result = compute_sf_coverage(
            ["Doc A", "Doc B"],
            [okf_passage("Doc A", 8), okf_passage("Doc B", 6)],
            [["Doc A", 3], ["Doc B", 0]],
        )
        assert result["sf_recall"] == 1.0
        assert result["doc_recall"] == 1.0
        assert result["sf_predicted"] == 14
        assert result["sf_retrieved"] == 2
        assert abs(result["sf_precision"] - 2 / 14) < 1e-9

    def test_partial_doc_recall(self):
        """Two gold docs, one retrieved → recall=0.5, doc_recall=0.5."""
        result = compute_sf_coverage(
            ["Doc A"],
            [okf_passage("Doc A", 4)],
            [["Doc A", 0], ["Doc B", 2]],
        )
        assert result["sf_recall"] == 0.5
        assert result["doc_recall"] == 0.5


# ---------------------------------------------------------------------------
# Missing sentence_count must raise ValueError, not silently inflate precision
# ---------------------------------------------------------------------------

class TestMissingSentenceCountRaises:
    def test_none_sentence_count_raises(self):
        with pytest.raises(ValueError, match="no valid sentence boundary"):
            compute_sf_coverage(["Doc A"], [bad_passage("Doc A")], [["Doc A", 0]])

    def test_zero_sentence_count_raises(self):
        """sentence_count=0 is not positive; must raise."""
        passage = {
            "title": "Doc A", "text": "...",
            "sent_start": None, "sent_end": None,
            "sentence_count": 0,
        }
        with pytest.raises(ValueError, match="no valid sentence boundary"):
            compute_sf_coverage(["Doc A"], [passage], [["Doc A", 0]])

    def test_negative_sentence_count_raises(self):
        passage = {
            "title": "Doc A", "text": "...",
            "sent_start": None, "sent_end": None,
            "sentence_count": -1,
        }
        with pytest.raises(ValueError, match="no valid sentence boundary"):
            compute_sf_coverage(["Doc A"], [passage], [["Doc A", 0]])

    def test_supporting_facts_never_used_for_predicted_set(self):
        """
        Verify that supporting_facts do NOT contribute to predicted_sf.
        A passage with sentence_count=3 should predict sents 0,1,2 — not
        a subset derived from the gold annotations.
        """
        # gold SF is sentence 2 of Doc A
        result = compute_sf_coverage(
            ["Doc A"],
            [okf_passage("Doc A", sentence_count=3)],
            [["Doc A", 2]],
        )
        # predicted must be {(Doc A, 0), (Doc A, 1), (Doc A, 2)} — 3 total
        assert result["sf_predicted"] == 3
        assert result["sf_retrieved"] == 1  # only sent 2 is gold


# ---------------------------------------------------------------------------
# RAG chunk-level evaluation
# ---------------------------------------------------------------------------

class TestRAGChunkLevelPrecision:
    def test_exact_coverage(self):
        """Chunk [0,2) predicts sents 0,1; gold is sent 1 → precision=0.5."""
        result = compute_sf_coverage(
            ["Doc A"],
            [rag_passage("Doc A", 0, 2)],
            [["Doc A", 1]],
        )
        assert result["sf_recall"] == 1.0
        assert abs(result["sf_precision"] - 0.5) < 1e-9

    def test_misses_gold_sentence(self):
        result = compute_sf_coverage(
            ["Doc A"],
            [rag_passage("Doc A", 0, 2)],
            [["Doc A", 3]],
        )
        assert result["sf_recall"] == 0.0
        assert result["doc_recall"] == 1.0

    def test_multiple_chunks_same_doc(self):
        result = compute_sf_coverage(
            ["Doc A"],
            [rag_passage("Doc A", 0, 3), rag_passage("Doc A", 3, 6)],
            [["Doc A", 4]],
        )
        assert result["sf_recall"] == 1.0


# ---------------------------------------------------------------------------
# passages_from_nav_steps validates sentence_count
# ---------------------------------------------------------------------------

class TestPassagesFromNavSteps:
    def test_valid_step_forwarded(self):
        from okf.navigation import NavigationStep
        step = NavigationStep(
            doc_id="d1", title="T", source="initial_retrieval",
            hop_depth=0, relevance_score=0.9, token_count=50,
            text="word " * 50, sentence_count=7,
        )
        passages = passages_from_nav_steps([step])
        assert passages[0]["sentence_count"] == 7
        assert passages[0]["sent_start"] is None
        assert passages[0]["sent_end"] is None

    def test_zero_sentence_count_raises(self):
        from okf.navigation import NavigationStep
        step = NavigationStep(
            doc_id="d1", title="T", source="initial_retrieval",
            hop_depth=0, relevance_score=0.9, token_count=5,
            text="text", sentence_count=0,
        )
        with pytest.raises(ValueError, match="sentence_count"):
            passages_from_nav_steps([step])

    def test_none_sentence_count_raises(self):
        """Simulate a step with no sentence_count attribute (future variant)."""
        class FakeStep:
            doc_id = "d1"
            title = "T"
            text = "text"
        with pytest.raises(ValueError, match="sentence_count"):
            passages_from_nav_steps([FakeStep()])


# ---------------------------------------------------------------------------
# passages_from_rag_hits_typed validates chunk_id
# ---------------------------------------------------------------------------

class TestPassagesFromRAGHitsTyped:
    def _make_hit(self, chunk_id, title="T", text="..."):
        class FakeHit:
            pass
        h = FakeHit()
        h.chunk_id = chunk_id
        h.title = title
        h.text = text
        return h

    def test_valid_chunk_id(self):
        hit = self._make_hit("doc_A_0_3")
        passages = passages_from_rag_hits_typed([hit])
        assert passages[0]["sent_start"] == 0
        assert passages[0]["sent_end"] == 3

    def test_invalid_chunk_id_raises(self):
        hit = self._make_hit("doc_A")  # no sent boundaries
        with pytest.raises(ValueError, match="chunk_id"):
            passages_from_rag_hits_typed([hit])


# ---------------------------------------------------------------------------
# RAG vs OKF consistency
# ---------------------------------------------------------------------------

class TestRAGvsOKFConsistency:
    def test_same_gold_sfs(self):
        supporting_facts = [["Doc A", 1], ["Doc B", 0]]
        rag_result = compute_sf_coverage(
            ["Doc A", "Doc B"],
            [rag_passage("Doc A", 0, 3), rag_passage("Doc B", 0, 2)],
            supporting_facts,
        )
        okf_result = compute_sf_coverage(
            ["Doc A", "Doc B"],
            [okf_passage("Doc A", 5), okf_passage("Doc B", 3)],
            supporting_facts,
        )
        assert rag_result["sf_total"] == okf_result["sf_total"] == 2
        assert rag_result["sf_retrieved"] == okf_result["sf_retrieved"] == 2
        assert okf_result["sf_predicted"] > rag_result["sf_predicted"]
        assert okf_result["sf_precision"] < rag_result["sf_precision"]

    def test_doc_recall_equal_when_same_docs_retrieved(self):
        supporting_facts = [["Doc A", 0]]
        rag_result = compute_sf_coverage(["Doc A"], [rag_passage("Doc A", 0, 1)], supporting_facts)
        okf_result = compute_sf_coverage(["Doc A"], [okf_passage("Doc A", 5)], supporting_facts)
        assert rag_result["doc_recall"] == okf_result["doc_recall"] == 1.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_supporting_facts(self):
        result = compute_sf_coverage(["Doc A"], [okf_passage("Doc A", 5)], [])
        assert result["sf_recall"] == 0.0

    def test_no_retrieval(self):
        result = compute_sf_coverage([], [], [["Doc A", 0]])
        assert result["sf_recall"] == 0.0

    def test_sf_f1_harmonic_mean(self):
        result = compute_sf_coverage(
            ["Doc A"],
            [okf_passage("Doc A", sentence_count=5)],
            [["Doc A", 0], ["Doc B", 0]],
        )
        p, r = result["sf_precision"], result["sf_recall"]
        if p + r > 0:
            assert abs(result["sf_f1"] - 2 * p * r / (p + r)) < 1e-9


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

class TestAggregateEvidenceMetrics:
    def test_aggregation_across_types(self):
        records = [
            {"sf_recall": 1.0, "sf_precision": 0.5, "sf_f1": 0.667,
             "doc_recall": 1.0, "type": "bridge"},
            {"sf_recall": 0.5, "sf_precision": 1.0, "sf_f1": 0.667,
             "doc_recall": 0.5, "type": "comparison"},
        ]
        result = aggregate_evidence_metrics(records)
        assert abs(result["sf_recall"] - 0.75) < 1e-9
        assert result["bridge_n"] == 1
        assert result["comparison_n"] == 1

    def test_empty_records(self):
        assert aggregate_evidence_metrics([]) == {}
