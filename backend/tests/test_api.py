import numpy as np
import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.rag import NO_DOCUMENTS_MESSAGE
from backend.app.vectorstore import VectorStore


class FakeEmbedder:
    def embed(self, texts):
        rng = np.random.default_rng(seed=0)
        return rng.random((len(texts), 8))


class FakeLLM:
    def invoke(self, prompt):
        return type("Response", (), {"content": "fake answer"})()


def _client(tmp_path, api_key="test-key"):
    settings = Settings(
        _env_file=None, groq_api_key=api_key, vector_store_dir=str(tmp_path / "vs")
    )
    app = create_app(
        settings=settings,
        embedder=FakeEmbedder(),
        store=VectorStore(str(tmp_path / "vs"), "test"),
        llm=FakeLLM(),
    )
    return TestClient(app)


def _pdf_bytes(content="Hello from a test PDF"):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), content)
    data = doc.tobytes()
    doc.close()
    return data


def test_stats_initially_empty(tmp_path):
    client = _client(tmp_path)
    response = client.get("/api/stats")
    assert response.status_code == 200
    body = response.json()
    assert body["document_count"] == 0
    assert body["embedding_model"] == "all-MiniLM-L6-v2"
    assert body["llm_model"] == "llama-3.1-8b-instant"


def test_upload_pdf_adds_chunks(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/api/upload",
        files={"files": ("test.pdf", _pdf_bytes(), "application/pdf")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["files"] == ["test.pdf"]
    assert body["chunks_added"] >= 1
    assert client.get("/api/stats").json()["document_count"] >= 1


def test_upload_rejects_non_pdf(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/api/upload", files={"files": ("notes.txt", b"plain text", "text/plain")}
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_chat_empty_store_returns_guidance(tmp_path):
    client = _client(tmp_path)
    response = client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 200
    assert response.json() == {"answer": NO_DOCUMENTS_MESSAGE, "sources": []}


def test_chat_returns_answer_with_sources(tmp_path):
    client = _client(tmp_path)
    client.post(
        "/api/upload",
        files={"files": ("test.pdf", _pdf_bytes("RAG facts inside"), "application/pdf")},
    )
    response = client.post("/api/chat", json={"message": "what is inside?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "fake answer"
    assert len(body["sources"]) >= 1
    assert "similarity" in body["sources"][0]


def test_chat_without_api_key_returns_503(tmp_path):
    client = _client(tmp_path, api_key="")
    response = client.post("/api/chat", json={"message": "hi"})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_ingest_sql_from_sqlite(tmp_path):
    db_path = tmp_path / "src.db"
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE facts (id INTEGER PRIMARY KEY, fact TEXT)"))
        conn.execute(text("INSERT INTO facts (fact) VALUES ('sky is blue')"))
    client = _client(tmp_path)
    response = client.post(
        "/api/ingest/sql", json={"connection_string": f"sqlite:///{db_path}"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["tables"] == ["facts"]
    assert body["chunks_added"] == 1


def test_ingest_sql_bad_connection_returns_400(tmp_path):
    client = _client(tmp_path)
    response = client.post(
        "/api/ingest/sql", json={"connection_string": "not-a-valid-url"}
    )
    assert response.status_code == 400


def test_reset_documents(tmp_path):
    client = _client(tmp_path)
    client.post(
        "/api/upload", files={"files": ("test.pdf", _pdf_bytes(), "application/pdf")}
    )
    assert client.get("/api/stats").json()["document_count"] >= 1
    response = client.delete("/api/documents")
    assert response.status_code == 200
    assert response.json() == {"status": "reset"}
    assert client.get("/api/stats").json()["document_count"] == 0
