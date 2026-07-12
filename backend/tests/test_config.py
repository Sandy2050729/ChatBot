from backend.app.config import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.groq_api_key == ""
    assert s.groq_model == "llama-3.1-8b-instant"
    assert s.embedding_model == "all-MiniLM-L6-v2"
    assert s.chunk_size == 1000
    assert s.chunk_overlap == 200
    assert s.vector_store_dir == "data/vector_store"
    assert s.collection_name == "documents"
    assert s.top_k == 5


def test_env_override(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    s = Settings(_env_file=None)
    assert s.groq_api_key == "test-key"
    assert s.chunk_size == 500
