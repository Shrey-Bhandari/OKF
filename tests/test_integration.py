"""
Integration tests: end-to-end pipeline on a tiny synthetic dataset.

These tests verify that the full pipeline runs without errors on a
small synthetic corpus, without requiring real data files or Ollama.
"""

import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.loader import build_document_collection, build_title_mention_links, make_document
from okf.converter import convert_collection
from rag.chunker import chunk_collection


SYNTHETIC_COLLECTION = {
    "Alpha_Article": make_document(
        "Alpha Article",
        [
            "Alpha Article is about the topic of alpha.",
            "It mentions Beta Article as a related concept.",
            "The study of alpha has a long history.",
        ]
    ),
    "Beta_Article": make_document(
        "Beta Article",
        [
            "Beta Article describes the beta phenomenon.",
            "Beta is closely related to Alpha Article in many ways.",
        ]
    ),
    "Gamma_Doc": make_document(
        "Gamma Doc",
        [
            "Gamma Doc discusses something completely different.",
            "No connection to other articles here.",
        ]
    ),
}

SYNTHETIC_QUESTIONS = [
    {
        "_id": "q001",
        "question": "What is Alpha Article about?",
        "answer": "alpha",
        "type": "bridge",
        "level": "hard",
        "supporting_facts": [["Alpha Article", 0]],
        "context": [
            ["Alpha Article", SYNTHETIC_COLLECTION["Alpha_Article"]["sentences"]],
            ["Beta Article", SYNTHETIC_COLLECTION["Beta_Article"]["sentences"]],
        ],
    }
]


class TestChunkerIntegration:
    def test_chunks_synthetic_collection(self):
        chunks = chunk_collection(SYNTHETIC_COLLECTION, chunk_size=30, chunk_overlap=5)
        assert len(chunks) > 0
        doc_ids = {c.doc_id for c in chunks}
        assert "Alpha_Article" in doc_ids

    def test_chunk_text_coverage(self):
        chunks = chunk_collection(SYNTHETIC_COLLECTION, chunk_size=30, chunk_overlap=5)
        all_text = " ".join(c.text for c in chunks if c.doc_id == "Alpha_Article")
        assert "alpha" in all_text.lower()


class TestOKFConverterIntegration:
    def test_converts_collection(self, tmp_path):
        link_map = build_title_mention_links(SYNTHETIC_COLLECTION)
        written = convert_collection(SYNTHETIC_COLLECTION, link_map, tmp_path)
        assert len(written) == 3
        for path in written.values():
            assert path.exists()
            content = path.read_text(encoding="utf-8")
            assert content.startswith("---")
            assert "type: Wikipedia Article Excerpt" in content

    def test_link_in_alpha_to_beta(self, tmp_path):
        link_map = build_title_mention_links(SYNTHETIC_COLLECTION)
        # Alpha mentions Beta
        assert "Beta_Article" in link_map.get("Alpha_Article", [])
        convert_collection(SYNTHETIC_COLLECTION, link_map, tmp_path)
        alpha_path = tmp_path / "Alpha_Article.md"
        content = alpha_path.read_text(encoding="utf-8")
        # Should contain a link to Beta Article
        assert "Beta_Article" in content or "Beta Article" in content


class TestFAISSIntegration:
    def test_build_and_search(self, tmp_path):
        """Build a small FAISS index and verify retrieval works."""
        from rag.embeddings import embed_texts
        from rag.indexer import build_faiss_index, load_faiss_index

        texts = [
            "Alpha article discusses alpha.",
            "Beta article covers beta.",
            "Gamma document is about gamma.",
        ]
        meta = [
            {"doc_id": "alpha", "title": "Alpha", "text": texts[0]},
            {"doc_id": "beta", "title": "Beta", "text": texts[1]},
            {"doc_id": "gamma", "title": "Gamma", "text": texts[2]},
        ]

        embeddings = embed_texts(texts)
        assert embeddings.shape == (3, 384)

        index_path = tmp_path / "test.index"
        meta_path = tmp_path / "test_meta.jsonl"
        index = build_faiss_index(embeddings, meta, index_path, meta_path)
        assert index.ntotal == 3

        # Reload
        loaded_index, loaded_meta = load_faiss_index(index_path, meta_path)
        assert loaded_index.ntotal == 3
        assert len(loaded_meta) == 3

        # Search
        query_vec = embed_texts(["alpha topic"]).astype("float32")
        distances, indices = loaded_index.search(query_vec, 1)
        assert indices[0][0] == 0  # alpha should be closest


class TestRAGRetrieverIntegration:
    def test_retrieve(self, tmp_path):
        from rag.embeddings import embed_texts, get_embedder
        from rag.indexer import build_faiss_index
        from rag.retriever import RAGRetriever

        texts = [
            "Alpha article discusses alpha extensively.",
            "Beta article covers beta phenomenon.",
        ]
        meta = [
            {"chunk_id": "alpha_0_1", "doc_id": "alpha", "title": "Alpha", "text": texts[0]},
            {"chunk_id": "beta_0_1", "doc_id": "beta", "title": "Beta", "text": texts[1]},
        ]
        embeddings = embed_texts(texts)
        index_path = tmp_path / "rag.index"
        meta_path = tmp_path / "rag_meta.jsonl"
        index = build_faiss_index(embeddings, meta, index_path, meta_path)
        embedder = get_embedder()

        retriever = RAGRetriever(
            faiss_index=index,
            meta=meta,
            embedder=embedder,
            top_k=2,
            token_budget=500,
        )

        result = retriever.retrieve("q1", "What is alpha about?")
        assert len(result.hits) >= 1
        # Alpha should rank higher for alpha query
        assert result.hits[0].doc_id == "alpha"
        assert result.total_tokens > 0


class TestOKFNavigatorIntegration:
    def test_navigate(self, tmp_path):
        from rag.embeddings import embed_texts, get_embedder
        from rag.indexer import build_faiss_index
        from okf.navigation import OKFNavigator

        collection = SYNTHETIC_COLLECTION.copy()
        link_map = build_title_mention_links(collection)
        convert_collection(collection, link_map, tmp_path)

        texts = [doc["text"] for doc in collection.values()]
        meta = [
            {"doc_id": doc_id, "title": doc["title"], "text": doc["text"]}
            for doc_id, doc in collection.items()
        ]
        embeddings = embed_texts(texts)
        index_path = tmp_path / "okf.index"
        meta_path = tmp_path / "okf_meta.jsonl"
        index = build_faiss_index(embeddings, meta, index_path, meta_path)
        embedder = get_embedder()

        navigator = OKFNavigator(
            bundle_dir=tmp_path,
            faiss_index=index,
            meta=meta,
            embedder=embedder,
            initial_k=2,
            max_nav_depth=2,
            token_budget=500,
        )

        result = navigator.navigate("q1", "What is Alpha Article about?")
        assert len(result.steps) >= 1
        assert result.total_tokens > 0
        retrieved_titles = [s.title for s in result.steps]
        assert "Alpha Article" in retrieved_titles
