"""Tests for prompt building."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generation.prompts import build_answer_prompt


class TestBuildAnswerPrompt:
    def test_contains_question(self):
        prompt = build_answer_prompt("Who directed Inception?", "Some evidence.")
        assert "Who directed Inception?" in prompt

    def test_contains_evidence(self):
        prompt = build_answer_prompt("Q?", "Evidence text here.")
        assert "Evidence text here." in prompt

    def test_empty_evidence_fallback(self):
        prompt = build_answer_prompt("Q?", "")
        assert "[No evidence retrieved]" in prompt

    def test_whitespace_evidence_fallback(self):
        prompt = build_answer_prompt("Q?", "   ")
        assert "[No evidence retrieved]" in prompt

    def test_both_systems_identical_prompt(self):
        """Confirm determinism: same inputs always produce same prompt."""
        q = "What is the capital of France?"
        e = "Paris is the capital."
        p1 = build_answer_prompt(q, e)
        p2 = build_answer_prompt(q, e)
        assert p1 == p2
