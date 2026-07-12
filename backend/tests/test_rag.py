import numpy as np
from langchain_core.documents import Document

from backend.app.config import Settings
from backend.app.rag import NO_DOCUMENTS_MESSAGE, RAGService
from backend.app.vectorstore import VectorStore


class FakeEmbedder:
    """Maps known texts to fixed vectors so ranking is deterministic."""

    VECTORS = {
        "apple": [1.0, 0.0, 0.0],
        "banana": [0.0, 1.0, 0.0],
        "about apples": [0.9, 0.1, 0.0],
    }

    def embed(self, texts):
        return np.array([self.VECTORS.get(t, [0.0, 0.0, 1.0]) for t in texts])


class FakeLLM:
    def __init__(self, reply="fake answer"):
        self.reply = reply
        self.last_prompt = None

    def invoke(self, prompt):
        self.last_prompt = prompt
        return type("Response", (), {"content": self.reply})()


def _service(tmp_path, llm=None):
    settings = Settings(_env_file=None, groq_api_key="k")
    embedder = FakeEmbedder()
    store = VectorStore(str(tmp_path), "test")
    return RAGService(embedder, store, settings, llm=llm or FakeLLM()), store, embedder


def test_answer_with_empty_store_skips_llm(tmp_path):
    llm = FakeLLM()
    service, _, _ = _service(tmp_path, llm=llm)
    result = service.answer("anything")
    assert result == {"answer": NO_DOCUMENTS_MESSAGE, "sources": []}
    assert llm.last_prompt is None


def test_retrieve_dedupes_identical_content(tmp_path):
    service, store, embedder = _service(tmp_path)
    docs = [Document(page_content="apple"), Document(page_content="apple")]
    store.add_documents(docs, embedder.embed(["apple", "apple"]))
    sources = service.retrieve("about apples", top_k=5)
    assert len(sources) == 1
    assert sources[0]["content"] == "apple"
    assert 0 < sources[0]["similarity"] <= 1


def test_retrieve_ranks_by_similarity(tmp_path):
    service, store, embedder = _service(tmp_path)
    docs = [Document(page_content="apple"), Document(page_content="banana")]
    store.add_documents(docs, embedder.embed(["apple", "banana"]))
    sources = service.retrieve("about apples", top_k=2)
    assert sources[0]["content"] == "apple"
    assert sources[0]["similarity"] > sources[1]["similarity"]


def test_answer_builds_context_and_returns_sources(tmp_path):
    llm = FakeLLM(reply="Apples are fruit.")
    service, store, embedder = _service(tmp_path, llm=llm)
    store.add_documents([Document(page_content="apple")], embedder.embed(["apple"]))
    result = service.answer("about apples", top_k=1)
    assert result["answer"] == "Apples are fruit."
    assert len(result["sources"]) == 1
    assert "apple" in llm.last_prompt
    assert "about apples" in llm.last_prompt
