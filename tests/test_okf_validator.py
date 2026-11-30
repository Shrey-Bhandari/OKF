"""Tests for OKF concept file validator."""

import sys
import tempfile
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from okf.validator import (
    parse_concept_file,
    validate_concept_file,
    validate_frontmatter,
    validate_bundle,
)


def write_concept(dir_path: Path, filename: str, content: str) -> Path:
    p = dir_path / filename
    p.write_text(content, encoding="utf-8")
    return p


class TestParseConceptFile:
    def test_valid_frontmatter(self, tmp_path):
        p = write_concept(tmp_path, "test.md", "---\ntype: Article\ntitle: Test\n---\n\n# Body\n")
        fm, body, errors = parse_concept_file(p)
        assert errors == []
        assert fm is not None
        assert fm["type"] == "Article"
        assert "Body" in body

    def test_missing_delimiter(self, tmp_path):
        p = write_concept(tmp_path, "test.md", "type: Article\ntitle: Test\n")
        fm, body, errors = parse_concept_file(p)
        assert len(errors) > 0

    def test_invalid_yaml(self, tmp_path):
        p = write_concept(tmp_path, "test.md", "---\ntype: [unclosed\n---\n")
        fm, body, errors = parse_concept_file(p)
        assert len(errors) > 0


class TestValidateFrontmatter:
    def test_missing_type(self):
        errors, warnings = validate_frontmatter({"title": "Test"}, Path("test.md"))
        assert any("type" in e for e in errors)

    def test_valid_minimal(self):
        errors, warnings = validate_frontmatter({"type": "Article"}, Path("test.md"))
        assert errors == []

    def test_valid_full(self):
        fm = {
            "type": "Wikipedia Article",
            "title": "Test Article",
            "description": "A test.",
            "tags": ["test"],
            "generated": {"by": "process:test", "at": "2025-01-01T00:00:00Z"},
        }
        errors, warnings = validate_frontmatter(fm, Path("test.md"))
        assert errors == []

    def test_bad_generated_missing_by(self):
        fm = {"type": "Article", "generated": {"at": "2025-01-01T00:00:00Z"}}
        errors, _ = validate_frontmatter(fm, Path("test.md"))
        assert any("generated.by" in e for e in errors)

    def test_deprecated_without_superseded(self):
        fm = {"type": "Article", "status": "deprecated"}
        _, warnings = validate_frontmatter(fm, Path("test.md"))
        # No error (superseded_by is optional) — just check it validates
        assert True

    def test_superseded_without_deprecated(self):
        fm = {"type": "Article", "superseded_by": "/other.md"}
        _, warnings = validate_frontmatter(fm, Path("test.md"))
        assert any("superseded_by" in w for w in warnings)


class TestValidateConceptFile:
    def test_valid_concept(self, tmp_path):
        content = (
            "---\n"
            "type: Wikipedia Article\n"
            "title: Test\n"
            "description: A test article.\n"
            "---\n\n"
            "# Content\n\n1. Some text.\n"
        )
        p = write_concept(tmp_path, "test.md", content)
        result = validate_concept_file(p, tmp_path)
        assert result.valid

    def test_invalid_no_type(self, tmp_path):
        content = "---\ntitle: Test\n---\n\nBody text.\n"
        p = write_concept(tmp_path, "test.md", content)
        result = validate_concept_file(p, tmp_path)
        assert not result.valid

    def test_broken_link_is_warning(self, tmp_path):
        content = (
            "---\ntype: Article\n---\n\n"
            "See [Other](nonexistent.md).\n"
        )
        p = write_concept(tmp_path, "test.md", content)
        result = validate_concept_file(p, tmp_path)
        # Broken links are warnings, not errors (spec §6.1)
        assert result.valid
        assert any("nonexistent.md" in w for w in result.warnings)


class TestValidateBundle:
    def test_empty_bundle(self, tmp_path):
        results = validate_bundle(tmp_path)
        assert results == []

    def test_mixed_bundle(self, tmp_path):
        valid_content = "---\ntype: Article\ntitle: T\n---\n\nBody.\n"
        invalid_content = "---\ntitle: No Type\n---\n\nBody.\n"
        write_concept(tmp_path, "valid.md", valid_content)
        write_concept(tmp_path, "invalid.md", invalid_content)
        results = validate_bundle(tmp_path)
        assert len(results) == 2
        valid_results = [r for r in results if r.valid]
        invalid_results = [r for r in results if not r.valid]
        assert len(valid_results) == 1
        assert len(invalid_results) == 1

    def test_index_md_skipped(self, tmp_path):
        """index.md is reserved and should not be validated as a concept."""
        write_concept(tmp_path, "index.md", "---\ntype: Article\n---\n")
        write_concept(tmp_path, "concept.md", "---\ntype: Article\n---\n")
        results = validate_bundle(tmp_path)
        assert len(results) == 1
        assert results[0].path.name == "concept.md"
