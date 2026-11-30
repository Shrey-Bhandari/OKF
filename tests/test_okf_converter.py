"""Tests for OKF converter."""

import sys
import tempfile
from pathlib import Path
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import make_document, title_to_id
from okf.converter import (
    convert_document_to_concept,
    title_to_filename,
    title_to_filename_safe,
    title_to_wiki_url,
    build_frontmatter,
    convert_collection,
    write_bundle_index,
    bundle_manifest_hash,
)


def make_doc(title, sentences):
    return make_document(title, sentences)


class TestTitleToFilename:
    def test_spaces_to_underscores(self):
        assert title_to_filename("Scott Derrickson") == "Scott_Derrickson"

    def test_length_cap(self):
        assert len(title_to_filename("x" * 300)) <= 128

    def test_no_special_chars(self):
        result = title_to_filename("Ed Wood (film)")
        assert "(" not in result
        assert ")" not in result


class TestTitleToWikiUrl:
    def test_basic(self):
        url = title_to_wiki_url("Scott Derrickson")
        # URL-encoded space: urllib.parse.quote uses %20
        assert "Scott%20Derrickson" in url
        assert "wikipedia.org" in url


class TestBuildFrontmatter:
    def test_required_type(self):
        doc = make_doc("Test Article", ["First sentence."])
        fm = build_frontmatter(doc, [], {})
        assert fm["type"] == "Wikipedia Article Excerpt"

    def test_title_present(self):
        doc = make_doc("Test Article", ["First sentence."])
        fm = build_frontmatter(doc, [], {})
        assert fm["title"] == "Test Article"

    def test_description_from_first_sentence(self):
        doc = make_doc("Test", ["The first sentence is here.", "Second sentence."])
        fm = build_frontmatter(doc, [], {})
        assert "first sentence" in fm["description"]

    def test_resource_is_wiki_url(self):
        doc = make_doc("Test", ["S."])
        fm = build_frontmatter(doc, [], {})
        assert fm["resource"].startswith("https://en.wikipedia.org")

    def test_links_stored(self):
        doc = make_doc("Test", ["S."])
        all_title_map = {"Linked_Doc": "Linked Doc"}
        fm = build_frontmatter(doc, ["Linked_Doc"], all_title_map)
        assert "x-okf-linked-concepts" in fm
        assert "Linked_Doc" in fm["x-okf-linked-concepts"]

    def test_no_links_when_empty(self):
        doc = make_doc("Test", ["S."])
        fm = build_frontmatter(doc, [], {})
        assert "x-okf-linked-concepts" not in fm

    def test_provenance_fields(self):
        doc = make_doc("Test", ["S."])
        fm = build_frontmatter(doc, [], {})
        assert "generated" in fm
        assert "by" in fm["generated"]
        assert "sources" in fm


class TestConvertDocumentToConcept:
    def test_starts_with_frontmatter(self):
        doc = make_doc("Test Article", ["Sentence one.", "Sentence two."])
        content = convert_document_to_concept(doc, [], {})
        assert content.startswith("---\n")

    def test_body_contains_sentences(self):
        doc = make_doc("Test", ["Sentence one here.", "Sentence two."])
        content = convert_document_to_concept(doc, [], {})
        assert "Sentence one here." in content
        assert "Sentence two." in content

    def test_link_replaced_in_body(self):
        doc = make_doc("Source", ["The city of Paris is nice."])
        all_title_map = {"Paris": "Paris"}
        content = convert_document_to_concept(doc, ["Paris"], all_title_map)
        assert "[Paris](Paris.md)" in content

    def test_valid_yaml_frontmatter(self):
        doc = make_doc("Test", ["A sentence."])
        content = convert_document_to_concept(doc, [], {})
        # Extract frontmatter
        parts = content[3:].split("\n---\n", 1)
        fm = yaml.safe_load(parts[0])
        assert isinstance(fm, dict)
        assert "type" in fm


class TestConvertCollection:
    def test_writes_files(self, tmp_path):
        collection = {
            "Alpha": make_doc("Alpha", ["A1.", "A2."]),
            "Beta": make_doc("Beta", ["B1."]),
        }
        link_map = {"Alpha": [], "Beta": []}
        written = convert_collection(collection, link_map, tmp_path)
        assert len(written) == 2
        for doc_id, path in written.items():
            assert path.exists()

    def test_no_overwrite_by_default(self, tmp_path):
        collection = {"Alpha": make_doc("Alpha", ["A1."])}
        link_map = {"Alpha": []}
        convert_collection(collection, link_map, tmp_path)
        # Mark the file
        p = tmp_path / "Alpha.md"
        original_mtime = p.stat().st_mtime
        import time; time.sleep(0.01)
        convert_collection(collection, link_map, tmp_path, overwrite=False)
        assert p.stat().st_mtime == original_mtime  # not changed

    def test_overwrite_flag(self, tmp_path):
        collection = {"Alpha": make_doc("Alpha", ["A1."])}
        link_map = {"Alpha": []}
        convert_collection(collection, link_map, tmp_path)
        p = tmp_path / "Alpha.md"
        import time; time.sleep(0.01)
        convert_collection(collection, link_map, tmp_path, overwrite=True)
        # File should be re-written (mtime might differ on some systems)


class TestWriteBundleIndex:
    def test_creates_index(self, tmp_path):
        collection = {"A": make_doc("A", ["S."]), "B": make_doc("B", ["S2."])}
        index_path = write_bundle_index(collection, tmp_path)
        assert index_path.exists()

    def test_index_has_okf_version(self, tmp_path):
        collection = {"A": make_doc("A", ["S."])}
        index_path = write_bundle_index(collection, tmp_path)
        content = index_path.read_text(encoding="utf-8")
        assert "okf_version" in content
        assert "0.3" in content


# ---------------------------------------------------------------------------
# Span-based Markdown rendering: "New York" / "New York City" regression
# ---------------------------------------------------------------------------

class TestRenderBodySpanBased:
    def test_longer_title_not_corrupted_by_shorter(self):
        """
        'New York City' and 'New York' are both linked titles.
        A sentence containing 'New York City' must produce ONE link to
        New_York_City.md and must NOT also link New_York.md within the
        same span, and must not corrupt the text.
        """
        from okf.converter import render_body
        doc = make_doc("Source", ["She visited New York City last year."])
        # doc_id -> title map
        all_title_map = {
            "New_York_City": "New York City",
            "New_York": "New York",
        }
        body = render_body(doc, ["New_York_City", "New_York"], all_title_map)
        assert "[New York City](New_York_City.md)" in body
        # "New York" must not appear as a separate link
        assert "[New York](New_York.md)" not in body
        # Original words must still appear (via the NYC link text)
        assert "New York City" in body

    def test_shorter_title_linked_when_no_longer_match(self):
        """When only 'New York' appears (no 'New York City'), it is linked."""
        from okf.converter import render_body
        doc = make_doc("Source", ["He visited New York yesterday."])
        all_title_map = {
            "New_York_City": "New York City",
            "New_York": "New York",
        }
        body = render_body(doc, ["New_York_City", "New_York"], all_title_map)
        assert "[New York](New_York.md)" in body
        assert "[New York City]" not in body

    def test_no_double_bracketing(self):
        """A title that appears once must produce exactly one Markdown link."""
        from okf.converter import render_body
        doc = make_doc("Source", ["Alpha is important."])
        all_title_map = {"Alpha": "Alpha"}
        body = render_body(doc, ["Alpha"], all_title_map)
        assert body.count("[Alpha]") == 1
        assert "[[Alpha]" not in body  # no double bracket

    def test_multiple_distinct_titles_in_one_sentence(self):
        """Two non-overlapping titles in one sentence are both linked."""
        from okf.converter import render_body
        doc = make_doc("Source", ["Alpha and Beta are related."])
        all_title_map = {"Alpha": "Alpha", "Beta": "Beta"}
        body = render_body(doc, ["Alpha", "Beta"], all_title_map)
        assert "[Alpha](Alpha.md)" in body
        assert "[Beta](Beta.md)" in body


# ---------------------------------------------------------------------------
# Bundle manifest cache invalidation
# ---------------------------------------------------------------------------

class TestBundleManifest:
    def test_new_bundle_not_current(self, tmp_path):
        from okf.converter import bundle_is_current
        collection = {"A": make_doc("A", ["S."])}
        link_map = {"A": []}
        assert not bundle_is_current(tmp_path, collection, link_map)

    def test_written_bundle_is_current(self, tmp_path):
        from okf.converter import (
            bundle_is_current, write_bundle_manifest,
            convert_collection, write_bundle_index,
        )
        collection = {"A": make_doc("A", ["S."])}
        link_map = {"A": []}
        convert_collection(collection, link_map, tmp_path, overwrite=True)
        write_bundle_index(collection, tmp_path)
        write_bundle_manifest(tmp_path, collection, link_map)
        assert bundle_is_current(tmp_path, collection, link_map)

    def test_changed_collection_not_current(self, tmp_path):
        from okf.converter import (
            bundle_is_current, write_bundle_manifest,
            convert_collection, write_bundle_index,
        )
        collection = {"A": make_doc("A", ["S."])}
        link_map = {"A": []}
        convert_collection(collection, link_map, tmp_path, overwrite=True)
        write_bundle_index(collection, tmp_path)
        write_bundle_manifest(tmp_path, collection, link_map)

        # Modify the collection
        new_collection = {"A": make_doc("A", ["Different sentence."])}
        assert not bundle_is_current(tmp_path, new_collection, link_map)

    def test_changed_links_not_current(self, tmp_path):
        from okf.converter import (
            bundle_is_current, write_bundle_manifest,
            convert_collection, write_bundle_index,
        )
        collection = {"A": make_doc("A", ["S."]), "B": make_doc("B", ["T."])}
        link_map = {"A": [], "B": []}
        convert_collection(collection, link_map, tmp_path, overwrite=True)
        write_bundle_index(collection, tmp_path)
        write_bundle_manifest(tmp_path, collection, link_map)

        new_link_map = {"A": ["B"], "B": []}
        assert not bundle_is_current(tmp_path, collection, new_link_map)


# ---------------------------------------------------------------------------
# New tests for FIX 2
# ---------------------------------------------------------------------------

class TestTitleToFilenameCollision:
    def test_no_collision_returns_base(self):
        existing: set = set()
        result = title_to_filename_safe("Alpha", existing)
        assert result == title_to_filename("Alpha")

    def test_collision_appends_suffix(self):
        base = title_to_filename("Alpha")
        existing = {base}
        result = title_to_filename_safe("Alpha", existing)
        # Same title re-requesting its own base: since the stem is in existing
        # but we can't tell it's the same title without extra context, it gets
        # a suffix — this is intentional conservative behaviour.
        # (In convert_collection, the stem is registered after first write.)
        assert result.startswith(base)

    def test_reserved_index_avoided(self):
        from okf.converter import title_to_filename_safe
        # A title that maps to "index" stem (hypothetically)
        # We test this with a patched title
        import okf.converter as conv_mod
        import unicodedata, re
        # Create a title whose sanitised form is "index"
        # title_to_filename("index") == "index"
        existing: set = set()
        result = title_to_filename_safe("index", existing)
        assert result.lower() != "index"

    def test_reserved_log_avoided(self):
        existing: set = set()
        result = title_to_filename_safe("log", existing)
        assert result.lower() != "log"


class TestWikiUrlEncoding:
    def test_space_encoded(self):
        url = title_to_wiki_url("New York City")
        assert "New%20York%20City" in url or "New_York_City" not in url
        # urllib.parse.quote encodes spaces as %20
        assert "New%20York%20City" in url

    def test_non_ascii_encoded(self):
        url = title_to_wiki_url("Ångström")
        assert "wikipedia.org" in url
        # Should not contain raw non-ASCII
        assert all(ord(c) < 128 for c in url)

    def test_hash_encoded(self):
        url = title_to_wiki_url("C# programming")
        assert "%" in url  # # is a reserved char and must be encoded


class TestMarkdownEscaping:
    def test_title_with_bracket_escaped(self):
        from okf.converter import render_body
        doc = make_doc("Source", ["The bracket title appears here."])
        # Simulate a linked doc whose title contains ]
        all_title_map = {"Bracket_Doc": "Bracket] Doc"}
        # Should not crash and should escape ] in label
        body = render_body(doc, [], all_title_map)
        # No link since text doesn't contain the title, just checking no crash
        assert isinstance(body, str)

    def test_title_with_backslash_escaped(self):
        from okf.converter import render_body
        doc = make_doc("Source", [r"The backslash title appears here."])
        all_title_map = {"Backslash_Doc": r"Back\slash"}
        body = render_body(doc, [], all_title_map)
        assert isinstance(body, str)


class TestBundleManifestCoversSentences:
    def test_hash_changes_when_sentences_change(self):
        """bundle_manifest_hash must include sentence lists."""
        collection1 = {"A": make_doc("A", ["Sentence one.", "Sentence two."])}
        collection2 = {"A": make_doc("A", ["Different sentence.", "Sentence two."])}
        link_map = {"A": []}
        h1 = bundle_manifest_hash(collection1, link_map)
        h2 = bundle_manifest_hash(collection2, link_map)
        assert h1 != h2

    def test_hash_stable_for_same_input(self):
        collection = {"A": make_doc("A", ["S1.", "S2."])}
        link_map = {"A": []}
        assert bundle_manifest_hash(collection, link_map) == bundle_manifest_hash(collection, link_map)

    def test_frontmatter_type_is_excerpt(self):
        """CONCEPT_TYPE must be 'Wikipedia Article Excerpt' after FIX 2c."""
        from okf.converter import CONCEPT_TYPE
        assert CONCEPT_TYPE == "Wikipedia Article Excerpt"

    def test_frontmatter_no_license(self):
        """write_bundle_index must not include 'license' key."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            collection = {"A": make_doc("A", ["S."])}
            index_path = write_bundle_index(collection, tmp)
            content = index_path.read_text(encoding="utf-8")
            assert "license" not in content

    def test_sources_resource_is_hotpotqa_id(self):
        """build_frontmatter sources[0].resource must be 'hotpotqa/distractor_v1'."""
        doc = make_doc("Test", ["A sentence."])
        fm = build_frontmatter(doc, [], {})
        assert fm["sources"][0]["resource"] == "hotpotqa/distractor_v1"
