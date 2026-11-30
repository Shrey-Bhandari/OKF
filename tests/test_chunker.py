"""Tests for text chunking."""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunker import chunk_document_by_sentences, Chunk


def make_doc(doc_id, title, sentences):
    return {
        "doc_id": doc_id,
        "title": title,
        "sentences": sentences,
        "text": " ".join(sentences),
    }


class TestChunkDocumentBySentences:
    def test_single_sentence(self):
        doc = make_doc("d1", "T1", ["One sentence."])
        chunks = chunk_document_by_sentences(doc, chunk_size=200)
        assert len(chunks) == 1
        assert chunks[0].text == "One sentence."

    def test_preserves_doc_id(self):
        doc = make_doc("my_doc", "My Doc", ["S1.", "S2."])
        chunks = chunk_document_by_sentences(doc)
        for c in chunks:
            assert c.doc_id == "my_doc"
            assert c.title == "My Doc"

    def test_chunk_ids_unique(self):
        sentences = [f"Sentence {i} with some words." for i in range(20)]
        doc = make_doc("d1", "T1", sentences)
        chunks = chunk_document_by_sentences(doc, chunk_size=30, chunk_overlap=10)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))  # all unique

    def test_empty_sentences_fallback(self):
        doc = {"doc_id": "d1", "title": "T1", "sentences": [], "text": "Some text here."}
        chunks = chunk_document_by_sentences(doc)
        assert len(chunks) == 1
        assert chunks[0].text == "Some text here."

    def test_all_text_covered(self):
        """Every sentence should appear in at least one chunk."""
        sentences = [f"Sentence number {i}." for i in range(10)]
        doc = make_doc("d1", "T1", sentences)
        chunks = chunk_document_by_sentences(doc, chunk_size=20, chunk_overlap=5)
        # Collect all text
        all_chunk_text = " ".join(c.text for c in chunks)
        for s in sentences:
            assert s in all_chunk_text

    def test_small_chunk_size(self):
        """Very small chunk size should still produce at least one chunk."""
        doc = make_doc("d1", "T1", ["A B C D E.", "F G H I J."])
        chunks = chunk_document_by_sentences(doc, chunk_size=1, chunk_overlap=0)
        assert len(chunks) >= 1

    def test_no_empty_chunks(self):
        sentences = [f"Word{i} word{i}." for i in range(5)]
        doc = make_doc("d1", "T1", sentences)
        chunks = chunk_document_by_sentences(doc, chunk_size=5, chunk_overlap=2)
        for c in chunks:
            assert c.text.strip() != ""
