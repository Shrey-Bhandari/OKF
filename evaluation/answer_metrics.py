"""
Answer quality metrics.

Implements HotpotQA-compatible Exact Match and F1 evaluation.

Reference: HotpotQA official evaluation script
  https://hotpotqa.github.io/

Normalisation:
  - Lowercase
  - Remove punctuation
  - Remove articles (a, an, the)
  - Collapse whitespace

These rules match the official HotpotQA evaluation logic exactly.
"""

from __future__ import annotations

import re
import string
from collections import Counter


def _normalize(text: str) -> str:
    """Apply HotpotQA normalisation to an answer string."""
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Collapse whitespace
    text = " ".join(text.split())
    return text


def exact_match(predicted: str, reference: str) -> float:
    """
    Exact Match score (0.0 or 1.0) after normalisation.
    Returns 1.0 when normalised strings are identical.
    """
    if _normalize(predicted) == _normalize(reference):
        return 1.0
    return 0.0


def answer_f1(predicted: str, reference: str) -> float:
    """
    Token-level F1 score between predicted and reference answers.
    Uses the same normalisation and bag-of-words approach as HotpotQA.
    """
    pred_tokens = _normalize(predicted).split()
    ref_tokens = _normalize(reference).split()

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    ref_counter = Counter(ref_tokens)

    common = pred_counter & ref_counter
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_answer_metrics(predicted: str, reference: str) -> dict:
    """Compute all answer-quality metrics for a single prediction."""
    # Handle generation unavailable marker
    if predicted.startswith("[GENERATION UNAVAILABLE"):
        return {
            "exact_match": 0.0,
            "answer_f1": 0.0,
            "generation_available": False,
        }
    return {
        "exact_match": exact_match(predicted, reference),
        "answer_f1": answer_f1(predicted, reference),
        "generation_available": True,
    }


def aggregate_answer_metrics(records: list[dict]) -> dict:
    """
    Aggregate answer metrics over a list of result records.

    Each record must have 'exact_match', 'answer_f1', 'type', 'level'.
    Records with exact_match=None or answer_f1=None (generation unavailable)
    are excluded from score averages but counted separately.
    """
    if not records:
        return {}

    em_scores = [r["exact_match"] for r in records if r.get("exact_match") is not None]
    f1_scores = [r["answer_f1"] for r in records if r.get("answer_f1") is not None]

    result = {
        "n": len(records),
        "exact_match": sum(em_scores) / len(em_scores) if em_scores else None,
        "answer_f1": sum(f1_scores) / len(f1_scores) if f1_scores else None,
        "generation_available_count": sum(
            1 for r in records if r.get("generation_available", True)
        ),
    }

    # Break down by question type
    for qtype in ("bridge", "comparison"):
        subset = [r for r in records if r.get("type") == qtype]
        if subset:
            sub_em = [r["exact_match"] for r in subset if r.get("exact_match") is not None]
            sub_f1 = [r["answer_f1"] for r in subset if r.get("answer_f1") is not None]
            if sub_em:
                result[f"{qtype}_exact_match"] = sum(sub_em) / len(sub_em)
            if sub_f1:
                result[f"{qtype}_answer_f1"] = sum(sub_f1) / len(sub_f1)
            result[f"{qtype}_n"] = len(subset)

    # Break down by difficulty
    for level in ("easy", "medium", "hard"):
        subset = [r for r in records if r.get("level") == level]
        if subset:
            sub_em = [r["exact_match"] for r in subset if r.get("exact_match") is not None]
            sub_f1 = [r["answer_f1"] for r in subset if r.get("answer_f1") is not None]
            if sub_em:
                result[f"{level}_exact_match"] = sum(sub_em) / len(sub_em)
            if sub_f1:
                result[f"{level}_answer_f1"] = sum(sub_f1) / len(sub_f1)
            result[f"{level}_n"] = len(subset)

    return result
