"""Tests for answer quality metrics."""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.answer_metrics import answer_f1, exact_match, compute_answer_metrics


class TestExactMatch:
    def test_identical(self):
        assert exact_match("yes", "yes") == 1.0

    def test_case_insensitive(self):
        assert exact_match("Yes", "yes") == 1.0
        assert exact_match("YES", "yes") == 1.0

    def test_article_removal(self):
        assert exact_match("the United States", "United States") == 1.0
        assert exact_match("a dog", "dog") == 1.0
        assert exact_match("an apple", "apple") == 1.0

    def test_punctuation(self):
        assert exact_match("New York.", "New York") == 1.0

    def test_different(self):
        assert exact_match("France", "Germany") == 0.0

    def test_empty(self):
        assert exact_match("", "") == 1.0
        assert exact_match("", "something") == 0.0

    def test_generation_unavailable(self):
        result = compute_answer_metrics("[GENERATION UNAVAILABLE: Ollama not reachable]", "yes")
        assert result["exact_match"] == 0.0
        assert result["generation_available"] == False


class TestAnswerF1:
    def test_identical(self):
        assert answer_f1("New York City", "New York City") == 1.0

    def test_partial_overlap(self):
        f1 = answer_f1("New York", "New York City")
        assert 0 < f1 < 1

    def test_no_overlap(self):
        assert answer_f1("France", "Germany") == 0.0

    def test_empty_both(self):
        assert answer_f1("", "") == 1.0

    def test_empty_predicted(self):
        assert answer_f1("", "something") == 0.0

    def test_empty_reference(self):
        assert answer_f1("something", "") == 0.0

    def test_case_normalised(self):
        assert answer_f1("FRANCE", "france") == 1.0

    def test_articles_removed(self):
        # "the" removed from both sides
        assert answer_f1("the director", "director") == 1.0


class TestAggregateAnswerMetrics:
    def test_aggregation(self):
        from evaluation.answer_metrics import aggregate_answer_metrics
        records = [
            {"exact_match": 1.0, "answer_f1": 1.0, "type": "bridge", "level": "hard"},
            {"exact_match": 0.0, "answer_f1": 0.5, "type": "comparison", "level": "hard"},
        ]
        result = aggregate_answer_metrics(records)
        assert result["exact_match"] == 0.5
        assert result["answer_f1"] == 0.75
        assert result["bridge_n"] == 1
        assert result["comparison_n"] == 1
