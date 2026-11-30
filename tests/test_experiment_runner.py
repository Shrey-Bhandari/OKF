"""
Tests for experiment runner helpers.

Tests _sample_cache_valid, CLI flag validation, generation-unavailable
answer metrics, and aggregation skipping of None values.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Helpers to create a valid sample + sidecar manifest
# ---------------------------------------------------------------------------

def _write_sample_and_manifest(
    path: Path,
    records: list[dict],
    seed: int,
    source: str,
) -> None:
    """Mimic what _save_samples_with_meta does."""
    path.write_text(json.dumps(records), encoding="utf-8")
    ids = sorted(r["_id"] for r in records if "_id" in r)
    ids_hash = hashlib.sha256(
        json.dumps(ids, separators=(",", ":")).encode()
    ).hexdigest()
    manifest = {
        "source_file": source,
        "sample_size": len(records),
        "seed": seed,
        "record_count": len(records),
        "sample_ids_hash": ids_hash,
    }
    Path(str(path) + ".manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# _sample_cache_valid
# ---------------------------------------------------------------------------

class TestSampleCacheValid:
    def test_valid_matching_manifest(self, tmp_path):
        from experiments.run_experiment import _sample_cache_valid
        p = tmp_path / "corpus.json"
        records = [{"_id": str(i)} for i in range(5)]
        _write_sample_and_manifest(p, records, seed=42, source="train.json")
        ok, reason = _sample_cache_valid(p, 5, 42, "train.json")
        assert ok, reason

    def test_wrong_sample_size(self, tmp_path):
        from experiments.run_experiment import _sample_cache_valid
        p = tmp_path / "corpus.json"
        records = [{"_id": str(i)} for i in range(5)]
        _write_sample_and_manifest(p, records, seed=42, source="train.json")
        ok, reason = _sample_cache_valid(p, 10, 42, "train.json")  # expect 10
        assert not ok
        assert "sample_size" in reason or "need" in reason

    def test_wrong_seed(self, tmp_path):
        from experiments.run_experiment import _sample_cache_valid
        p = tmp_path / "corpus.json"
        records = [{"_id": str(i)} for i in range(5)]
        _write_sample_and_manifest(p, records, seed=42, source="train.json")
        ok, reason = _sample_cache_valid(p, 5, 99, "train.json")  # wrong seed
        assert not ok
        assert "seed" in reason

    def test_wrong_source(self, tmp_path):
        from experiments.run_experiment import _sample_cache_valid
        p = tmp_path / "corpus.json"
        records = [{"_id": str(i)} for i in range(5)]
        _write_sample_and_manifest(p, records, seed=42, source="train.json")
        ok, reason = _sample_cache_valid(p, 5, 42, "dev.json")  # wrong source
        assert not ok
        assert "source" in reason

    def test_missing_file(self, tmp_path):
        from experiments.run_experiment import _sample_cache_valid
        p = tmp_path / "nonexistent.json"
        ok, reason = _sample_cache_valid(p, 5, 42, "train.json")
        assert not ok

    def test_missing_manifest(self, tmp_path):
        from experiments.run_experiment import _sample_cache_valid
        p = tmp_path / "corpus.json"
        p.write_text(json.dumps([{"_id": "0"}] * 5), encoding="utf-8")
        # No sidecar manifest
        ok, reason = _sample_cache_valid(p, 5, 42, "train.json")
        assert not ok
        assert "manifest" in reason


# ---------------------------------------------------------------------------
# Mutually exclusive CLI flags
# ---------------------------------------------------------------------------

class TestMutuallyExclusiveFlags:
    def test_both_flags_raises_system_exit(self):
        """--rag-only and --okf-only together must cause parser.error (SystemExit)."""
        import subprocess
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent.parent / "experiments" / "run_experiment.py"),
                "--rag-only",
                "--okf-only",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert "mutually exclusive" in result.stderr.lower() or "error" in result.stderr.lower()


# ---------------------------------------------------------------------------
# Generation-unavailable produces None answer metrics
# ---------------------------------------------------------------------------

class TestGenerationUnavailableMetrics:
    def test_aggregate_skips_none_em(self):
        from evaluation.answer_metrics import aggregate_answer_metrics
        records = [
            {"exact_match": None, "answer_f1": None, "generation_available": False,
             "type": "bridge", "level": "hard"},
            {"exact_match": None, "answer_f1": None, "generation_available": False,
             "type": "bridge", "level": "hard"},
        ]
        result = aggregate_answer_metrics(records)
        assert result["exact_match"] is None
        assert result["answer_f1"] is None
        assert result["generation_available_count"] == 0

    def test_aggregate_mixes_none_and_values(self):
        from evaluation.answer_metrics import aggregate_answer_metrics
        records = [
            {"exact_match": 1.0, "answer_f1": 1.0, "generation_available": True,
             "type": "bridge", "level": "hard"},
            {"exact_match": None, "answer_f1": None, "generation_available": False,
             "type": "bridge", "level": "hard"},
        ]
        result = aggregate_answer_metrics(records)
        assert result["exact_match"] == 1.0
        assert result["answer_f1"] == 1.0
        assert result["generation_available_count"] == 1

    def test_aggregate_all_available(self):
        from evaluation.answer_metrics import aggregate_answer_metrics
        records = [
            {"exact_match": 0.5, "answer_f1": 0.6, "generation_available": True,
             "type": "bridge", "level": "hard"},
            {"exact_match": 0.5, "answer_f1": 0.4, "generation_available": True,
             "type": "comparison", "level": "easy"},
        ]
        result = aggregate_answer_metrics(records)
        assert abs(result["exact_match"] - 0.5) < 1e-9
        assert abs(result["answer_f1"] - 0.5) < 1e-9
        assert result["generation_available_count"] == 2
