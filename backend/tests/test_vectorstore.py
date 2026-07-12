import numpy as np
import pytest
from langchain_core.documents import Document

from backend.app.embeddings import EmbeddingManager
from backend.app.vectorstore import VectorStore


def _docs(n):
    return [Document(page_content=f"document {i}", metadata={"source": "t"}) for i in range(n)]


def _embeddings(n, dim=8):
    rng = np.random.default_rng(seed=42)
    return rng.random((n, dim))


def test_embedding_manager_is_lazy():
    manager = EmbeddingManager("all-MiniLM-L6-v2")
    assert manager.is_loaded is False


def test_add_documents_adds_exactly_n(tmp_path):
    # Regression test for the notebook bug: collection.add() was called inside
    # the per-document loop, inserting each batch prefix repeatedly.
    store = VectorStore(str(tmp_path), "test")
    added = store.add_documents(_docs(4), _embeddings(4))
    assert added == 4
    assert store.count() == 4


def test_add_documents_length_mismatch_raises(tmp_path):
    store = VectorStore(str(tmp_path), "test")
    with pytest.raises(ValueError):
        store.add_documents(_docs(3), _embeddings(2))


def test_query_returns_nearest_first(tmp_path):
    store = VectorStore(str(tmp_path), "test")
    docs = [Document(page_content="apple"), Document(page_content="banana")]
    embs = np.array([[1.0, 0.0], [0.0, 1.0]])
    store.add_documents(docs, embs)
    hits = store.query([1.0, 0.05], top_k=1)
    assert len(hits) == 1
    assert hits[0]["content"] == "apple"
    assert "distance" in hits[0]


def test_query_empty_store_returns_empty(tmp_path):
    store = VectorStore(str(tmp_path), "test")
    assert store.query([1.0, 0.0], top_k=5) == []


def test_query_top_k_capped_at_count(tmp_path):
    store = VectorStore(str(tmp_path), "test")
    store.add_documents(_docs(2), _embeddings(2))
    hits = store.query(_embeddings(1)[0], top_k=10)
    assert len(hits) == 2


def test_reset_empties_store(tmp_path):
    store = VectorStore(str(tmp_path), "test")
    store.add_documents(_docs(3), _embeddings(3))
    store.reset()
    assert store.count() == 0
