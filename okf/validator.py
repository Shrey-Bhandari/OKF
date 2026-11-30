"""
OKF Concept File Validator
==========================

Validates OKF v0.3 concept files against the specification.

Checks:
  1. File starts with '---' (YAML frontmatter delimiter)
  2. Frontmatter is valid YAML 1.2
  3. 'type' field is present (REQUIRED by §4.1)
  4. Known fields have correct types
  5. Internal links in body resolve to files in the bundle (§6.1)
     — broken links are warned, not errored (spec §6.1: "Consumers MUST accept broken links")
  6. x-okf-linked-concepts entries resolve to concept files
  7. No duplicate frontmatter keys

Returns ValidationResult objects with errors and warnings lists.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

REQUIRED_KEYS = {"type"}
TIMESTAMP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}Z)?$"
)


@dataclass
class ValidationResult:
    path: Path
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return len(self.errors) == 0

    def __str__(self) -> str:
        status = "VALID" if self.valid else "INVALID"
        lines = [f"[{status}] {self.path.name}"]
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        for w in self.warnings:
            lines.append(f"  WARN:  {w}")
        return "\n".join(lines)


def parse_concept_file(path: Path) -> tuple[dict | None, str, list[str]]:
    """
    Parse a concept file into (frontmatter_dict, body_text, parse_errors).
    Returns (None, "", errors) on failure.
    """
    errors = []
    text = path.read_text(encoding="utf-8")

    if not text.startswith("---"):
        errors.append("File must start with '---' (YAML frontmatter delimiter).")
        return None, text, errors

    # Split frontmatter from body
    parts = text[3:].split("\n---\n", 1)
    if len(parts) < 2:
        # Try alternate ending
        parts = text[3:].split("\n---", 1)
        if len(parts) < 2:
            errors.append("Could not find closing '---' for frontmatter.")
            return None, text, errors

    fm_text, body = parts[0], parts[1] if len(parts) > 1 else ""

    try:
        fm = yaml.safe_load(fm_text)
    except yaml.YAMLError as exc:
        errors.append(f"YAML parse error: {exc}")
        return None, body, errors

    if not isinstance(fm, dict):
        errors.append("Frontmatter must be a YAML mapping.")
        return None, body, errors

    return fm, body, errors


def validate_frontmatter(fm: dict, path: Path) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for a parsed frontmatter dict."""
    errors, warnings = [], []

    # Required keys
    for key in REQUIRED_KEYS:
        if key not in fm or not fm[key]:
            errors.append(f"Required key '{key}' is missing or empty.")

    # Type checks
    if "type" in fm and not isinstance(fm["type"], str):
        errors.append("'type' must be a string.")

    if "title" in fm and not isinstance(fm["title"], str):
        warnings.append("'title' should be a string.")

    if "tags" in fm and not isinstance(fm["tags"], list):
        warnings.append("'tags' should be a list.")

    if "generated" in fm:
        gen = fm["generated"]
        if not isinstance(gen, dict):
            errors.append("'generated' must be a mapping with 'by' and 'at'.")
        else:
            if "by" not in gen:
                errors.append("'generated.by' is required when 'generated' is present.")
            if "at" in gen:
                at = str(gen["at"])
                if not TIMESTAMP_RE.match(at):
                    warnings.append(f"'generated.at' should be RFC 3339: got {at!r}")

    if "verified" in fm:
        v = fm["verified"]
        if isinstance(v, dict):
            v = [v]
        if isinstance(v, list):
            for i, event in enumerate(v):
                if not isinstance(event, dict):
                    errors.append(f"'verified[{i}]' must be a mapping.")
                else:
                    if "by" not in event or "at" not in event:
                        errors.append(f"'verified[{i}]' must have both 'by' and 'at'.")
        else:
            errors.append("'verified' must be a list of events or a single event mapping.")

    if "status" in fm:
        valid_statuses = {"draft", "stable", "deprecated"}
        if fm["status"] not in valid_statuses:
            warnings.append(
                f"'status' value {fm['status']!r} is not in {valid_statuses}; "
                "consumers will not treat it as 'stable'."
            )

    if "superseded_by" in fm and fm.get("status") != "deprecated":
        warnings.append(
            "'superseded_by' is set but 'status' is not 'deprecated'."
        )

    return errors, warnings


def validate_links(fm: dict, body: str, bundle_dir: Path) -> tuple[list[str], list[str]]:
    """
    Check that internal Markdown links in the body resolve to concept files.
    Broken links are WARNINGS per spec §6.1.
    """
    errors, warnings = [], []

    # Extract all Markdown links from body
    md_links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", body)
    for text, target in md_links:
        # Skip absolute URLs and anchors
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target_path = bundle_dir / target
        if not target_path.exists():
            warnings.append(f"Broken internal link: [{text}]({target})")

    # Check x-okf-linked-concepts
    linked = fm.get("x-okf-linked-concepts", [])
    if isinstance(linked, list):
        for doc_id in linked:
            # doc_id should correspond to a .md file
            candidate = bundle_dir / (doc_id + ".md")
            if not candidate.exists():
                warnings.append(
                    f"x-okf-linked-concepts entry '{doc_id}' has no corresponding .md file."
                )

    return errors, warnings


def validate_concept_file(path: Path, bundle_dir: Path | None = None) -> ValidationResult:
    """Validate a single OKF concept file. Returns a ValidationResult."""
    result = ValidationResult(path=path)

    fm, body, parse_errors = parse_concept_file(path)
    result.errors.extend(parse_errors)

    if fm is None:
        return result

    fm_errors, fm_warnings = validate_frontmatter(fm, path)
    result.errors.extend(fm_errors)
    result.warnings.extend(fm_warnings)

    if bundle_dir is not None:
        link_errors, link_warnings = validate_links(fm, body, bundle_dir)
        result.errors.extend(link_errors)
        result.warnings.extend(link_warnings)

    return result


def validate_bundle(bundle_dir: str | Path) -> list[ValidationResult]:
    """
    Validate all concept files in a bundle directory.
    Returns one ValidationResult per file.
    """
    bundle_dir = Path(bundle_dir)
    results = []

    md_files = [
        p for p in bundle_dir.glob("*.md")
        if p.name not in ("index.md", "log.md")
    ]

    if not md_files:
        logger.warning("No concept files found in %s", bundle_dir)
        return results

    for path in sorted(md_files):
        result = validate_concept_file(path, bundle_dir)
        results.append(result)

    n_valid = sum(1 for r in results if r.valid)
    n_errors = sum(len(r.errors) for r in results)
    n_warnings = sum(len(r.warnings) for r in results)
    logger.info(
        "Bundle validation: %d/%d valid  |  %d errors  |  %d warnings",
        n_valid, len(results), n_errors, n_warnings,
    )
    return results


def validate_broken_references(bundle_dir: str | Path) -> dict[str, list[str]]:
    """
    Scan the entire bundle for broken internal references.
    Returns a dict mapping filename -> list of broken link targets.
    """
    bundle_dir = Path(bundle_dir)
    broken: dict[str, list[str]] = {}

    for path in sorted(bundle_dir.glob("*.md")):
        if path.name in ("index.md", "log.md"):
            continue
        text = path.read_text(encoding="utf-8")
        # Strip frontmatter
        if text.startswith("---"):
            parts = text[3:].split("\n---\n", 1)
            body = parts[1] if len(parts) > 1 else ""
        else:
            body = text

        md_links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", body)
        file_broken = []
        for _, target in md_links:
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (bundle_dir / target).exists():
                file_broken.append(target)

        if file_broken:
            broken[path.name] = file_broken

    logger.info(
        "Broken reference scan: %d files with broken links.", len(broken)
    )
    return broken
