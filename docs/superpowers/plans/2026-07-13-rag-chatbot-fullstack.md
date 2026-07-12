# RAG Chatbot Full-Stack Rebuild Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the notebook RAG prototype into a resume-ready full-stack app: FastAPI backend exposing the pipeline as a REST API + React chat frontend, with the duplicate-insert bug fixed.

**Architecture:** Layered backend package `backend/app` (config / ingestion / embeddings / vectorstore / rag / routes) with singletons wired in a `create_app()` factory and stored on `app.state`. React + Vite frontend talks to `/api/*` through a dev proxy. ChromaDB persists at `data/vector_store` (gitignored, rebuilt clean).

**Tech Stack:** Python ≥3.13 (uv-managed), FastAPI, ChromaDB, sentence-transformers `all-MiniLM-L6-v2`, LangChain (community loaders + text splitters), langchain-groq (`llama-3.1-8b-instant`), pytest + httpx TestClient; React 18 + Vite 6, handwritten CSS.

## Global Constraints

- Python `>=3.13`, dependencies managed by `uv` (`uv add`, `uv run`); spec: `docs/superpowers/specs/2026-07-12-rag-chatbot-fullstack-design.md`
- All backend commands run from repo root `D:\Projects\ChatBot`
- Backend serve command: `uv run uvicorn backend.app.main:create_app --factory --reload`
- Tests: `uv run pytest` (unit tests must NOT download models or hit the network — use fakes)
- Frontend: React + Vite, **no UI component libraries**, handwritten CSS, dev server proxies `/api` → `http://127.0.0.1:8000`
- `.env` is gitignored and never committed; `.env.example` is committed
- Config env var names: `GROQ_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `VECTOR_STORE_DIR`, `COLLECTION_NAME`, `TOP_K`
- Windows environment: PowerShell for commands; paths with forward slashes work in git/uv/npm

---

### Task 1: Backend scaffold, dependencies, config, repo hygiene

**Files:**
- Create: `backend/__init__.py`, `backend/app/__init__.py`, `backend/app/config.py`, `backend/tests/test_config.py`, `conftest.py` (repo root, empty), `.env.example`
- Modify: `pyproject.toml` (deps via `uv add`, pytest config), `.gitignore`
- Delete: `main.py` (placeholder), `data/vector_store/` (polluted store, also `git rm --cached`)

**Interfaces:**
- Produces: `backend.app.config.Settings` — pydantic-settings class, fields: `groq_api_key: str = ""`, `groq_model: str = "llama-3.1-8b-instant"`, `embedding_model: str = "all-MiniLM-L6-v2"`, `chunk_size: int = 1000`, `chunk_overlap: int = 200`, `vector_store_dir: str = "data/vector_store"`, `collection_name: str = "documents"`, `top_k: int = 5`. Reads `.env`. Tests construct with `Settings(_env_file=None, ...)`.

- [ ] **Step 1: Add dependencies**

```powershell
uv add fastapi "uvicorn[standard]" pydantic-settings python-multipart
uv add --dev pytest httpx
```

Expected: resolves and updates `pyproject.toml` + `uv.lock`. (First run may take minutes — torch etc. install into a fresh `.venv`.)

- [ ] **Step 2: Add pytest config to `pyproject.toml`** (append at end):

```toml
[tool.pytest.ini_options]
testpaths = ["backend/tests"]
```

- [ ] **Step 3: Repo hygiene**

Create empty files `backend/__init__.py`, `backend/app/__init__.py`, and empty `conftest.py` at repo root (makes pytest put the repo root on `sys.path`).

Replace `.gitignore` content with:

```gitignore
.venv/
__pycache__/
*.pyc
.env
data/
frontend/node_modules/
frontend/dist/
.pytest_cache/
```

Remove polluted artifacts:

```powershell
git rm -r --cached data/vector_store
Remove-Item -Recurse -Force data/vector_store
git rm main.py
```

Create `.env.example`:

```
# Copy to .env and fill in. Get a key at https://console.groq.com/keys
GROQ_API_KEY=
# Optional overrides (defaults shown)
# GROQ_MODEL=llama-3.1-8b-instant
# EMBEDDING_MODEL=all-MiniLM-L6-v2
# CHUNK_SIZE=1000
# CHUNK_OVERLAP=200
# VECTOR_STORE_DIR=data/vector_store
# COLLECTION_NAME=documents
# TOP_K=5
```

- [ ] **Step 4: Write the failing test** — `backend/tests/test_config.py`:

```python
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
```

- [ ] **Step 5: Run test to verify it fails**

Run: `uv run pytest backend/tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'backend.app.config'`

- [ ] **Step 6: Implement** — `backend/app/config.py`:

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    vector_store_dir: str = "data/vector_store"
    collection_name: str = "documents"
    top_k: int = 5
```

- [ ] **Step 7: Run test to verify it passes**

Run: `uv run pytest backend/tests/test_config.py -v`
Expected: 2 passed

- [ ] **Step 8: Commit**

```powershell
git add -A
git commit -m "feat: backend scaffold, settings, repo hygiene (remove polluted vector store)"
```

---

### Task 2: Ingestion module (PDF + SQL loaders, chunking)

**Files:**
- Create: `backend/app/ingestion.py`
- Test: `backend/tests/test_ingestion.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `load_pdf(path: str | Path) -> list[Document]` — metadata gets `source` (file name) and `file_type: "pdf"`.
  - `load_sql_tables(connection_string: str) -> list[Document]` — one Document per row across all tables; metadata: `table_name`, `file_type: "sql"`. Raises `sqlalchemy.exc.SQLAlchemyError` (or subclasses) on bad connection strings/unreachable DBs.
  - `split_documents(documents, chunk_size=1000, chunk_overlap=200) -> list[Document]`

- [ ] **Step 1: Write the failing tests** — `backend/tests/test_ingestion.py`:

```python
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from sqlalchemy import create_engine, text

from backend.app.ingestion import load_pdf, load_sql_tables, split_documents


def _make_pdf(path: Path, content: str) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), content)
    doc.save(str(path))
    doc.close()


def test_load_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    _make_pdf(pdf_path, "Hello RAG world")
    docs = load_pdf(pdf_path)
    assert len(docs) == 1
    assert "Hello RAG world" in docs[0].page_content
    assert docs[0].metadata["source"] == "sample.pdf"
    assert docs[0].metadata["file_type"] == "pdf"


def test_load_sql_tables(tmp_path):
    db_path = tmp_path / "test.db"
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)"))
        conn.execute(text("INSERT INTO notes (body) VALUES ('hello'), ('world')"))
    docs = load_sql_tables(f"sqlite:///{db_path}")
    assert len(docs) == 2
    assert all(d.metadata["table_name"] == "notes" for d in docs)
    assert all(d.metadata["file_type"] == "sql" for d in docs)
    assert "hello" in docs[0].page_content


def test_split_documents_chunks_long_text():
    docs = [Document(page_content="word " * 600, metadata={"source": "x"})]
    chunks = split_documents(docs, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 500 for c in chunks)
    assert all(c.metadata["source"] == "x" for c in chunks)


def test_split_documents_short_text_is_single_chunk():
    docs = [Document(page_content="short text", metadata={})]
    chunks = split_documents(docs)
    assert len(chunks) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest backend/tests/test_ingestion.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'backend.app.ingestion'`

- [ ] **Step 3: Implement** — `backend/app/ingestion.py`:

```python
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader, SQLDatabaseLoader
from langchain_community.utilities import SQLDatabase
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import create_engine


def load_pdf(path: str | Path) -> list[Document]:
    documents = PyMuPDFLoader(str(path)).load()
    for doc in documents:
        doc.metadata["source"] = Path(path).name
        doc.metadata["file_type"] = "pdf"
    return documents


def load_sql_tables(connection_string: str) -> list[Document]:
    engine = create_engine(connection_string)
    db = SQLDatabase(engine)
    documents: list[Document] = []
    for table_name in db.get_usable_table_names():
        loader = SQLDatabaseLoader(
            query=f"SELECT * FROM {table_name}",
            db=db,
            page_content_mapper=lambda row: str(row),
            metadata_mapper=lambda row, table_name=table_name: {
                "table_name": table_name,
                "file_type": "sql",
            },
        )
        documents.extend(loader.load())
    return documents


def split_documents(
    documents: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest backend/tests/test_ingestion.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```powershell
git add backend/app/ingestion.py backend/tests/test_ingestion.py
git commit -m "feat: ingestion module for PDF and SQL sources with chunking"
```

---

### Task 3: Embeddings manager + vector store (duplicate-insert bug fix)

**Files:**
- Create: `backend/app/embeddings.py`, `backend/app/vectorstore.py`
- Test: `backend/tests/test_vectorstore.py`

**Interfaces:**
- Consumes: `langchain_core.documents.Document`.
- Produces:
  - `EmbeddingManager(model_name: str)` with `.embed(texts: list[str]) -> np.ndarray` and `.is_loaded -> bool`. Model loads lazily on first `.embed()` call — constructing it must not download anything.
  - `VectorStore(persist_directory: str, collection_name: str = "documents")` with `.count() -> int`, `.add_documents(documents, embeddings) -> int` (returns number added; raises `ValueError` on length mismatch), `.query(embedding, top_k) -> list[dict]` (dicts with keys `id`, `content`, `metadata`, `distance`), `.reset() -> None`.

- [ ] **Step 1: Write the failing tests** — `backend/tests/test_vectorstore.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest backend/tests/test_vectorstore.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement** — `backend/app/embeddings.py`:

```python
import numpy as np


class EmbeddingManager:
    """Wraps a sentence-transformers model, loaded lazily on first use."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._get_model().encode(list(texts), show_progress_bar=False)
```

and `backend/app/vectorstore.py`:

```python
import uuid
from typing import Any

import chromadb
from langchain_core.documents import Document


class VectorStore:
    def __init__(self, persist_directory: str, collection_name: str = "documents"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def count(self) -> int:
        return self.collection.count()

    def add_documents(self, documents: list[Document], embeddings) -> int:
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents and embeddings must match")
        if not documents:
            return 0
        ids, metadatas, texts, vectors = [], [], [], []
        for doc, embedding in zip(documents, embeddings):
            ids.append(f"doc_{uuid.uuid4().hex}")
            metadata = dict(doc.metadata)
            metadata["content_length"] = len(doc.page_content)
            metadatas.append(metadata)
            texts.append(doc.page_content)
            vectors.append([float(x) for x in embedding])
        self.collection.add(
            ids=ids, metadatas=metadatas, embeddings=vectors, documents=texts
        )
        return len(ids)

    def query(self, embedding, top_k: int) -> list[dict[str, Any]]:
        total = self.count()
        if total == 0:
            return []
        results = self.collection.query(
            query_embeddings=[[float(x) for x in embedding]],
            n_results=min(top_k, total),
        )
        return [
            {"id": doc_id, "content": content, "metadata": metadata, "distance": distance}
            for doc_id, content, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest backend/tests/test_vectorstore.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```powershell
git add backend/app/embeddings.py backend/app/vectorstore.py backend/tests/test_vectorstore.py
git commit -m "feat: lazy embedding manager and vector store with single-batch add (fixes duplicate-insert bug)"
```

---

### Task 4: RAG service (retrieval + dedup + Groq answer)

**Files:**
- Create: `backend/app/rag.py`
- Test: `backend/tests/test_rag.py`

**Interfaces:**
- Consumes: `EmbeddingManager.embed`, `VectorStore.query/.count`, `Settings`.
- Produces:
  - `backend.app.rag.NO_DOCUMENTS_MESSAGE: str`
  - `RAGService(embedder, store, settings, llm=None)` — `llm` is injectable for tests; any object with `.invoke(prompt) -> obj-with-.content`. Real LLM (`ChatGroq`) is created lazily.
  - `.retrieve(query: str, top_k: int) -> list[dict]` — dicts `{content, metadata, similarity}` where `similarity = round(1 / (1 + distance), 4)`; results deduped by `content`, order preserved.
  - `.answer(query: str, top_k: int | None = None) -> dict` — `{"answer": str, "sources": list[dict]}`; empty store returns `NO_DOCUMENTS_MESSAGE` with `sources: []` without calling the LLM.

- [ ] **Step 1: Write the failing tests** — `backend/tests/test_rag.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest backend/tests/test_rag.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement** — `backend/app/rag.py`:

```python
from typing import Any

from backend.app.config import Settings

PROMPT_TEMPLATE = """You are a helpful assistant that answers questions using only the provided context.
If the context does not contain the answer, say you don't know based on the ingested documents.

Context:
{context}

Question: {question}

Answer:"""

NO_DOCUMENTS_MESSAGE = (
    "The knowledge base is empty. Upload a PDF or connect a SQL database "
    "from the sidebar, then ask your question again."
)


class RAGService:
    def __init__(self, embedder, store, settings: Settings, llm=None):
        self.embedder = embedder
        self.store = store
        self.settings = settings
        self._llm = llm

    def _get_llm(self):
        if self._llm is None:
            from langchain_groq import ChatGroq

            self._llm = ChatGroq(
                api_key=self.settings.groq_api_key,
                model=self.settings.groq_model,
                temperature=0.1,
                max_tokens=1024,
            )
        return self._llm

    def retrieve(self, query: str, top_k: int) -> list[dict[str, Any]]:
        embedding = self.embedder.embed([query])[0]
        seen: set[str] = set()
        sources = []
        for hit in self.store.query(embedding, top_k=top_k):
            if hit["content"] in seen:
                continue
            seen.add(hit["content"])
            sources.append(
                {
                    "content": hit["content"],
                    "metadata": hit["metadata"],
                    "similarity": round(1 / (1 + hit["distance"]), 4),
                }
            )
        return sources

    def answer(self, query: str, top_k: int | None = None) -> dict[str, Any]:
        if self.store.count() == 0:
            return {"answer": NO_DOCUMENTS_MESSAGE, "sources": []}
        sources = self.retrieve(query, top_k or self.settings.top_k)
        context = "\n\n".join(source["content"] for source in sources)
        prompt = PROMPT_TEMPLATE.format(context=context, question=query)
        response = self._get_llm().invoke(prompt)
        return {"answer": response.content.strip(), "sources": sources}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest backend/tests/test_rag.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```powershell
git add backend/app/rag.py backend/tests/test_rag.py
git commit -m "feat: RAG service with deduped retrieval and lazy Groq LLM"
```

---

### Task 5: FastAPI app factory + API routes

**Files:**
- Create: `backend/app/main.py`, `backend/app/routes.py`
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Consumes: everything from Tasks 1–4 (exact names as defined there).
- Produces:
  - `backend.app.main.create_app(settings=None, embedder=None, store=None, llm=None) -> FastAPI` — defaults build real components from `Settings()`; keyword args inject fakes for tests. Components stored on `app.state` as `settings`, `embedder`, `store`, `rag`.
  - REST API (all under `/api`): `POST /api/upload` (multipart `files`), `POST /api/ingest/sql` (`{connection_string}`), `POST /api/chat` (`{message, top_k?}`), `GET /api/stats`, `DELETE /api/documents` — request/response shapes per the spec table.

- [ ] **Step 1: Write the failing tests** — `backend/tests/test_api.py`:

```python
import numpy as np
import pymupdf
import pytest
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest backend/tests/test_api.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'backend.app.main'`

- [ ] **Step 3: Implement** — `backend/app/routes.py`:

```python
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from backend.app.ingestion import load_pdf, load_sql_tables, split_documents

router = APIRouter(prefix="/api")


class ChatRequest(BaseModel):
    message: str
    top_k: int | None = None


class SqlIngestRequest(BaseModel):
    connection_string: str


def _ingest(request: Request, documents) -> int:
    state = request.app.state
    chunks = split_documents(
        documents, state.settings.chunk_size, state.settings.chunk_overlap
    )
    if not chunks:
        return 0
    embeddings = state.embedder.embed([chunk.page_content for chunk in chunks])
    return state.store.add_documents(chunks, embeddings)


@router.post("/upload")
async def upload_pdfs(request: Request, files: list[UploadFile] = File(...)):
    documents = []
    names = []
    for file in files:
        name = file.filename or "unnamed"
        if not name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400, detail=f"Only PDF files are supported, got: {name}"
            )
        content = await file.read()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(content)
        tmp.close()
        try:
            docs = load_pdf(tmp.name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not read {name}: {exc}")
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        for doc in docs:
            doc.metadata["source"] = name
        documents.extend(docs)
        names.append(name)
    return {"files": names, "chunks_added": _ingest(request, documents)}


@router.post("/ingest/sql")
def ingest_sql(request: Request, body: SqlIngestRequest):
    try:
        documents = load_sql_tables(body.connection_string)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not connect to database: {exc}"
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"SQL ingestion failed: {exc}")
    tables = sorted({doc.metadata.get("table_name", "?") for doc in documents})
    return {"tables": tables, "chunks_added": _ingest(request, documents)}


@router.post("/chat")
def chat(request: Request, body: ChatRequest):
    state = request.app.state
    if not state.settings.groq_api_key:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not set. Add it to your .env file and restart the backend.",
        )
    try:
        return state.rag.answer(body.message, top_k=body.top_k)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}")


@router.get("/stats")
def stats(request: Request):
    state = request.app.state
    return {
        "document_count": state.store.count(),
        "embedding_model": state.settings.embedding_model,
        "llm_model": state.settings.groq_model,
    }


@router.delete("/documents")
def reset_documents(request: Request):
    request.app.state.store.reset()
    return {"status": "reset"}
```

and `backend/app/main.py`:

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import Settings
from backend.app.embeddings import EmbeddingManager
from backend.app.rag import RAGService
from backend.app.routes import router
from backend.app.vectorstore import VectorStore


def create_app(settings=None, embedder=None, store=None, llm=None) -> FastAPI:
    settings = settings or Settings()
    embedder = embedder or EmbeddingManager(settings.embedding_model)
    store = store or VectorStore(settings.vector_store_dir, settings.collection_name)

    app = FastAPI(title="RAG Chatbot API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.store = store
    app.state.rag = RAGService(embedder, store, settings, llm=llm)
    app.include_router(router)
    return app
```

- [ ] **Step 4: Run full test suite**

Run: `uv run pytest -v`
Expected: all tests pass (config 2, ingestion 4, vectorstore 7, rag 4, api 9 = 26)

- [ ] **Step 5: Smoke-test the server starts**

Run: `uv run uvicorn backend.app.main:create_app --factory --port 8000` (background), then `curl http://127.0.0.1:8000/api/stats`, then stop the server.
Expected: JSON with `document_count: 0` (embedding model may download on this first real startup — that is fine, it is lazy so startup itself is fast).

- [ ] **Step 6: Commit**

```powershell
git add backend/app/main.py backend/app/routes.py backend/tests/test_api.py
git commit -m "feat: FastAPI app factory and REST API for upload, SQL ingest, chat, stats, reset"
```

---

### Task 6: Frontend scaffold + API client

**Files:**
- Create: `frontend/package.json`, `frontend/vite.config.js`, `frontend/index.html`, `frontend/src/main.jsx`, `frontend/src/api.js`, placeholder `frontend/src/App.jsx`, `frontend/src/index.css` (empty for now)

**Interfaces:**
- Produces: `frontend/src/api.js` exporting `sendChat(message, topK?)`, `uploadPdfs(files)`, `ingestSql(connectionString)`, `getStats()`, `resetDocs()` — all return Promises resolving to parsed JSON; on non-OK responses they throw `Error(body.detail || statusText)`. Task 7 components consume these exact names.

- [ ] **Step 1: Create scaffold files**

`frontend/package.json`:

```json
{
  "name": "rag-chatbot-frontend",
  "private": true,
  "version": "1.0.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "^18.3.1",
    "react-dom": "^18.3.1"
  },
  "devDependencies": {
    "@vitejs/plugin-react": "^4.3.4",
    "vite": "^6.0.5"
  }
}
```

`frontend/vite.config.js`:

```js
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
})
```

`frontend/index.html`:

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>RAG Chatbot</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>
```

`frontend/src/main.jsx`:

```jsx
import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './index.css'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
```

`frontend/src/App.jsx` (placeholder, replaced in Task 7):

```jsx
export default function App() {
  return <div>RAG Chatbot</div>
}
```

`frontend/src/index.css`: create empty file.

`frontend/src/api.js`:

```js
async function handle(response) {
  if (!response.ok) {
    let detail
    try {
      const body = await response.json()
      detail = body.detail
    } catch {
      detail = null
    }
    throw new Error(detail || response.statusText)
  }
  return response.json()
}

export function sendChat(message, topK) {
  return fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, top_k: topK ?? null }),
  }).then(handle)
}

export function uploadPdfs(files) {
  const form = new FormData()
  ;[...files].forEach((file) => form.append('files', file))
  return fetch('/api/upload', { method: 'POST', body: form }).then(handle)
}

export function ingestSql(connectionString) {
  return fetch('/api/ingest/sql', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ connection_string: connectionString }),
  }).then(handle)
}

export function getStats() {
  return fetch('/api/stats').then(handle)
}

export function resetDocs() {
  return fetch('/api/documents', { method: 'DELETE' }).then(handle)
}
```

- [ ] **Step 2: Install and verify build**

```powershell
cd frontend
npm install
npm run build
cd ..
```

Expected: `vite build` completes with `✓ built in …` and a `frontend/dist/` output.

- [ ] **Step 3: Commit**

```powershell
git add frontend
git commit -m "feat: frontend scaffold with Vite, React, and API client"
```

---

### Task 7: Frontend chat UI + sidebar + styling

**Files:**
- Create: `frontend/src/components/Chat.jsx`, `frontend/src/components/Message.jsx`, `frontend/src/components/Sidebar.jsx`
- Modify: `frontend/src/App.jsx` (replace placeholder), `frontend/src/index.css` (full styling)

**Interfaces:**
- Consumes: `frontend/src/api.js` functions exactly as defined in Task 6. Chat responses: `{answer, sources: [{content, metadata, similarity}]}`; stats: `{document_count, embedding_model, llm_model}`.

- [ ] **Step 1: Replace `frontend/src/App.jsx`**

```jsx
import { useCallback, useEffect, useState } from 'react'
import Chat from './components/Chat'
import Sidebar from './components/Sidebar'
import { getStats } from './api'

export default function App() {
  const [stats, setStats] = useState(null)

  const refreshStats = useCallback(() => {
    getStats()
      .then(setStats)
      .catch(() => setStats(null))
  }, [])

  useEffect(() => {
    refreshStats()
  }, [refreshStats])

  return (
    <div className="app">
      <Sidebar stats={stats} onKnowledgeBaseChange={refreshStats} />
      <Chat />
    </div>
  )
}
```

- [ ] **Step 2: Create `frontend/src/components/Chat.jsx`**

```jsx
import { useEffect, useRef, useState } from 'react'
import Message from './Message'
import { sendChat } from '../api'

export default function Chat() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const bottomRef = useRef(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function handleSend(event) {
    event.preventDefault()
    const text = input.trim()
    if (!text || loading) return
    setInput('')
    setMessages((prev) => [...prev, { role: 'user', content: text }])
    setLoading(true)
    try {
      const res = await sendChat(text)
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', content: res.answer, sources: res.sources },
      ])
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', content: err.message, error: true },
      ])
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="chat">
      <header className="chat-header">
        <h1>RAG Chatbot</h1>
        <p>Ask questions about your documents — answers cite their sources</p>
      </header>
      <div className="messages">
        {messages.length === 0 && !loading && (
          <div className="empty-state">
            <div className="empty-icon">💬</div>
            <p>Upload a PDF or connect a database in the sidebar, then ask a question.</p>
          </div>
        )}
        {messages.map((message, index) => (
          <Message key={index} message={message} />
        ))}
        {loading && (
          <div className="message assistant">
            <div className="bubble typing">
              <span /><span /><span />
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>
      <form className="composer" onSubmit={handleSend}>
        <input
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder="Ask something about your documents…"
          aria-label="Chat message"
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Send
        </button>
      </form>
    </main>
  )
}
```

- [ ] **Step 3: Create `frontend/src/components/Message.jsx`**

```jsx
export default function Message({ message }) {
  const { role, content, sources, error } = message
  return (
    <div className={`message ${role}`}>
      <div className={`bubble${error ? ' error' : ''}`}>
        <p className="bubble-text">{content}</p>
        {sources?.length > 0 && (
          <details className="sources">
            <summary>Sources ({sources.length})</summary>
            {sources.map((source, index) => (
              <div className="source" key={index}>
                <div className="source-head">
                  <span className="source-name">
                    {source.metadata?.source || source.metadata?.table_name || 'unknown'}
                  </span>
                  <span className="source-score">
                    {Math.round(source.similarity * 100)}% match
                  </span>
                </div>
                <p className="source-text">
                  {source.content.length > 300
                    ? `${source.content.slice(0, 300)}…`
                    : source.content}
                </p>
              </div>
            ))}
          </details>
        )}
      </div>
    </div>
  )
}
```

- [ ] **Step 4: Create `frontend/src/components/Sidebar.jsx`**

```jsx
import { useRef, useState } from 'react'
import { ingestSql, resetDocs, uploadPdfs } from '../api'

export default function Sidebar({ stats, onKnowledgeBaseChange }) {
  const fileInputRef = useRef(null)
  const [dragOver, setDragOver] = useState(false)
  const [status, setStatus] = useState(null)
  const [connectionString, setConnectionString] = useState('')
  const [confirmReset, setConfirmReset] = useState(false)

  async function handleFiles(fileList) {
    const pdfs = [...fileList].filter((file) =>
      file.name.toLowerCase().endsWith('.pdf'),
    )
    if (pdfs.length === 0) {
      setStatus({ kind: 'err', text: 'Only PDF files are supported' })
      return
    }
    setStatus({ kind: 'busy', text: `Uploading ${pdfs.length} file(s)…` })
    try {
      const res = await uploadPdfs(pdfs)
      setStatus({
        kind: 'ok',
        text: `Added ${res.chunks_added} chunks from ${res.files.length} file(s)`,
      })
      onKnowledgeBaseChange()
    } catch (err) {
      setStatus({ kind: 'err', text: err.message })
    }
  }

  async function handleSqlSubmit(event) {
    event.preventDefault()
    const conn = connectionString.trim()
    if (!conn) return
    setStatus({ kind: 'busy', text: 'Ingesting database…' })
    try {
      const res = await ingestSql(conn)
      setStatus({
        kind: 'ok',
        text: `Ingested ${res.tables.length} table(s), ${res.chunks_added} chunks`,
      })
      onKnowledgeBaseChange()
    } catch (err) {
      setStatus({ kind: 'err', text: err.message })
    }
  }

  async function handleReset() {
    if (!confirmReset) {
      setConfirmReset(true)
      return
    }
    setConfirmReset(false)
    try {
      await resetDocs()
      setStatus({ kind: 'ok', text: 'Knowledge base reset' })
      onKnowledgeBaseChange()
    } catch (err) {
      setStatus({ kind: 'err', text: err.message })
    }
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-title">
        <span className="logo">📚</span>
        <div>
          <h2>Knowledge Base</h2>
          <p>{stats ? `${stats.document_count} chunks stored` : 'backend offline'}</p>
        </div>
      </div>

      <section className="panel">
        <h3>Upload PDFs</h3>
        <div
          className={`dropzone${dragOver ? ' drag-over' : ''}`}
          onDragOver={(event) => {
            event.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(event) => {
            event.preventDefault()
            setDragOver(false)
            handleFiles(event.dataTransfer.files)
          }}
          onClick={() => fileInputRef.current?.click()}
        >
          <p>Drop PDFs here or click to browse</p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf"
            multiple
            hidden
            onChange={(event) => {
              handleFiles(event.target.files)
              event.target.value = ''
            }}
          />
        </div>
      </section>

      <section className="panel">
        <h3>SQL Database</h3>
        <form onSubmit={handleSqlSubmit}>
          <input
            type="text"
            value={connectionString}
            onChange={(event) => setConnectionString(event.target.value)}
            placeholder="mysql+pymysql://user:pass@host:3306/db"
            aria-label="SQL connection string"
          />
          <button type="submit" disabled={!connectionString.trim()}>
            Ingest tables
          </button>
        </form>
      </section>

      {status && <div className={`status ${status.kind}`}>{status.text}</div>}

      <div className="sidebar-footer">
        {stats && (
          <div className="stats">
            <div>
              <span className="stat-label">Embeddings</span>
              <span className="stat-value">{stats.embedding_model}</span>
            </div>
            <div>
              <span className="stat-label">LLM</span>
              <span className="stat-value">{stats.llm_model}</span>
            </div>
          </div>
        )}
        <button className={`reset${confirmReset ? ' arm' : ''}`} onClick={handleReset}>
          {confirmReset ? 'Click again to confirm reset' : 'Reset knowledge base'}
        </button>
      </div>
    </aside>
  )
}
```

- [ ] **Step 5: Replace `frontend/src/index.css`**

```css
:root {
  --bg: #0f1117;
  --bg-raised: #171a23;
  --bg-panel: #1d212d;
  --border: #2a2f3e;
  --text: #e6e9f0;
  --text-dim: #9aa1b5;
  --accent: #6c8cff;
  --accent-strong: #4f6ef7;
  --user-bubble: #4f6ef7;
  --error: #e5534b;
  --ok: #3fb27f;
}

* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}

body {
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  background: var(--bg);
  color: var(--text);
}

.app {
  display: flex;
  height: 100vh;
}

/* ---------- Sidebar ---------- */
.sidebar {
  width: 320px;
  flex-shrink: 0;
  background: var(--bg-raised);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  gap: 16px;
  padding: 20px;
  overflow-y: auto;
}

.sidebar-title {
  display: flex;
  align-items: center;
  gap: 12px;
}

.sidebar-title .logo {
  font-size: 28px;
}

.sidebar-title h2 {
  font-size: 16px;
}

.sidebar-title p {
  font-size: 12px;
  color: var(--text-dim);
}

.panel {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px;
}

.panel h3 {
  font-size: 13px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-dim);
  margin-bottom: 10px;
}

.dropzone {
  border: 1.5px dashed var(--border);
  border-radius: 8px;
  padding: 22px 12px;
  text-align: center;
  color: var(--text-dim);
  font-size: 13px;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s;
}

.dropzone:hover,
.dropzone.drag-over {
  border-color: var(--accent);
  background: rgba(108, 140, 255, 0.08);
  color: var(--text);
}

.panel form {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.panel input[type='text'] {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 9px 10px;
  color: var(--text);
  font-size: 12px;
}

.panel input[type='text']:focus {
  outline: none;
  border-color: var(--accent);
}

.panel button,
.composer button {
  background: var(--accent-strong);
  border: none;
  border-radius: 6px;
  color: white;
  padding: 9px 12px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}

.panel button:disabled,
.composer button:disabled {
  opacity: 0.45;
  cursor: default;
}

.status {
  font-size: 13px;
  border-radius: 8px;
  padding: 10px 12px;
  border: 1px solid var(--border);
}

.status.ok { color: var(--ok); }
.status.err { color: var(--error); }
.status.busy { color: var(--text-dim); }

.sidebar-footer {
  margin-top: auto;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.stats {
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 12px;
}

.stats > div {
  display: flex;
  justify-content: space-between;
}

.stat-label { color: var(--text-dim); }
.stat-value { font-family: Consolas, monospace; }

button.reset {
  background: transparent;
  border: 1px solid var(--border);
  border-radius: 6px;
  color: var(--text-dim);
  padding: 9px;
  font-size: 12px;
  cursor: pointer;
}

button.reset.arm {
  border-color: var(--error);
  color: var(--error);
}

/* ---------- Chat ---------- */
.chat {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.chat-header {
  padding: 18px 28px;
  border-bottom: 1px solid var(--border);
}

.chat-header h1 { font-size: 18px; }

.chat-header p {
  font-size: 13px;
  color: var(--text-dim);
}

.messages {
  flex: 1;
  overflow-y: auto;
  padding: 24px 28px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.empty-state {
  margin: auto;
  text-align: center;
  color: var(--text-dim);
  font-size: 14px;
}

.empty-icon {
  font-size: 40px;
  margin-bottom: 10px;
}

.message {
  display: flex;
}

.message.user { justify-content: flex-end; }
.message.assistant { justify-content: flex-start; }

.bubble {
  max-width: 72%;
  border-radius: 14px;
  padding: 12px 16px;
  font-size: 14px;
  line-height: 1.55;
}

.message.user .bubble {
  background: var(--user-bubble);
  color: white;
  border-bottom-right-radius: 4px;
}

.message.assistant .bubble {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-bottom-left-radius: 4px;
}

.bubble.error {
  border-color: var(--error);
  color: var(--error);
}

.bubble-text { white-space: pre-wrap; }

/* Sources */
.sources {
  margin-top: 10px;
  border-top: 1px solid var(--border);
  padding-top: 8px;
}

.sources summary {
  cursor: pointer;
  font-size: 12px;
  color: var(--accent);
  user-select: none;
}

.source {
  margin-top: 8px;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
}

.source-head {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  margin-bottom: 4px;
}

.source-name { color: var(--text-dim); font-weight: 600; }
.source-score { color: var(--accent); }

.source-text {
  font-size: 12px;
  color: var(--text-dim);
  line-height: 1.45;
}

/* Typing indicator */
.typing {
  display: flex;
  gap: 5px;
  align-items: center;
  min-height: 20px;
}

.typing span {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--text-dim);
  animation: pulse 1.2s infinite ease-in-out;
}

.typing span:nth-child(2) { animation-delay: 0.2s; }
.typing span:nth-child(3) { animation-delay: 0.4s; }

@keyframes pulse {
  0%, 80%, 100% { opacity: 0.25; transform: scale(0.85); }
  40% { opacity: 1; transform: scale(1); }
}

/* Composer */
.composer {
  display: flex;
  gap: 10px;
  padding: 16px 28px 22px;
  border-top: 1px solid var(--border);
}

.composer input {
  flex: 1;
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 16px;
  color: var(--text);
  font-size: 14px;
}

.composer input:focus {
  outline: none;
  border-color: var(--accent);
}

.composer button {
  padding: 0 22px;
  border-radius: 10px;
}

/* Scrollbars */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
```

- [ ] **Step 6: Verify build**

```powershell
cd frontend
npm run build
cd ..
```

Expected: `✓ built in …` with no errors.

- [ ] **Step 7: Commit**

```powershell
git add frontend/src
git commit -m "feat: chat UI with source citations, sidebar with upload/SQL/reset"
```

---

### Task 8: README rewrite + requirements cleanup

**Files:**
- Modify: `README.md` (full rewrite), `requirements.txt` (dedupe + add web deps)

**Interfaces:** none (docs only).

- [ ] **Step 1: Replace `requirements.txt`**

```
# Source of truth is pyproject.toml (uv). This file is a convenience mirror.
chromadb
fastapi
langchain
langchain-community
langchain-core
langchain-groq
langchain-text-splitters
pydantic-settings
pymupdf
pymysql
pypdf
python-multipart
sentence-transformers
sqlalchemy
uvicorn[standard]
```

- [ ] **Step 2: Replace `README.md`**

```markdown
# RAG Chatbot — Chat with your PDFs and Databases

A full-stack Retrieval-Augmented Generation (RAG) application. Upload PDFs or
connect a SQL database, then ask questions in a chat UI — answers are generated
by Groq's `llama-3.1-8b-instant` and every answer cites the retrieved source
chunks with similarity scores.

## Features

- **PDF ingestion** — drag-and-drop upload, parsed with PyMuPDF
- **SQL ingestion** — point it at any SQLAlchemy connection string (MySQL, SQLite, …) and every table row becomes a searchable document
- **Semantic search** — sentence-transformers `all-MiniLM-L6-v2` embeddings stored in a persistent ChromaDB index
- **Grounded answers with citations** — the LLM answers only from retrieved context; the UI shows each source chunk and its similarity score
- **Clean REST API** — FastAPI backend with typed request/response models and meaningful error codes
- **Tested** — pytest suite covering chunking, vector store (including a regression test for a real duplicate-insert bug), retrieval dedup, and every API endpoint using fake embeddings/LLM (no network needed)

## Architecture

```
┌──────────────┐     /api/*      ┌───────────────────────────────┐
│ React + Vite │ ──────────────▶ │ FastAPI                       │
│  chat UI     │                 │  ingestion → chunking →       │
│  sidebar     │ ◀────────────── │  embeddings → ChromaDB        │
└──────────────┘  answer+sources │  retrieval → Groq LLM         │
                                 └───────────────────────────────┘
```

Backend layout (`backend/app/`): `config.py` (settings), `ingestion.py`
(PDF/SQL loaders + chunking), `embeddings.py`, `vectorstore.py`, `rag.py`
(retrieval + answer generation), `routes.py` (API), `main.py` (app factory).

## API

| Endpoint | Description |
|---|---|
| `POST /api/upload` | Upload PDF file(s), returns chunks added |
| `POST /api/ingest/sql` | Ingest all tables from a connection string |
| `POST /api/chat` | `{message, top_k?}` → `{answer, sources[]}` |
| `GET /api/stats` | Chunk count + model info |
| `DELETE /api/documents` | Reset the knowledge base |

## Getting Started

Prereqs: Python 3.13+, [uv](https://docs.astral.sh/uv/), Node 18+, a free
[Groq API key](https://console.groq.com/keys).

```bash
# 1. Backend
uv sync
cp .env.example .env          # then paste your GROQ_API_KEY into .env
uv run uvicorn backend.app.main:create_app --factory --reload

# 2. Frontend (second terminal)
cd frontend
npm install
npm run dev                   # opens http://localhost:5173
```

Run the tests:

```bash
uv run pytest
```

## Notes

- The exploratory prototype that preceded this app lives in
  `notebook/document.ipynb`, kept as a development record. It contained a
  duplicate-insert bug (ChromaDB `add()` called inside the batch-building
  loop) that is fixed and regression-tested in `backend/tests/test_vectorstore.py`.
- **Security note:** an API key committed early in this repo's history has been
  revoked. Secrets live only in `.env` (gitignored).
```

- [ ] **Step 3: Commit**

```powershell
git add README.md requirements.txt
git commit -m "docs: rewrite README for full-stack app, clean up requirements"
```

---

### Task 9: End-to-end verification

**Files:** none created (manual verification with real services).

- [ ] **Step 1: Create `.env`** — copy `.env.example` to `.env`. **PAUSE and ask the user to paste their Groq API key into `.env`** (never echo the key into the terminal or commit it).

- [ ] **Step 2: Run the full test suite one more time**

Run: `uv run pytest -v`
Expected: all pass.

- [ ] **Step 3: Start both servers**

Terminal 1: `uv run uvicorn backend.app.main:create_app --factory --port 8000` (background)
Terminal 2: `cd frontend; npm run dev` (background)

- [ ] **Step 4: API-level e2e** — generate a small test PDF (pymupdf script writing a few facts), then:

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/api/upload -F "files=@scratch_test.pdf"
curl.exe -s -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" -d '{"message": "<question about the PDF facts>"}'
```

Expected: upload returns `chunks_added >= 1`; chat returns a grounded answer with non-empty `sources` (real Groq call). Also verify error path: `POST /api/ingest/sql` with `mysql+pymysql://root:@127.0.0.1:3307/rag_db` returns 400 with a clear message (no MySQL running).

- [ ] **Step 5: Browser e2e** — open `http://localhost:5173`, upload the test PDF via the sidebar, ask the question in the chat, confirm: typing indicator appears, answer renders, Sources section expands with similarity scores, stats update, reset button works (two-click confirm).

- [ ] **Step 6: Final commit & report** — commit anything outstanding, summarize results to the user (including reminding them to revoke the old leaked Groq key).

---

## Self-Review Notes

- Spec coverage: bug fixes (Task 3 regression test, Task 1 store deletion, Task 4 dedup, naming fixed throughout), API table (Task 5), frontend features (Tasks 6–7), README/security note (Task 8), e2e (Task 9). MySQL error-path verification in Task 9 Step 4.
- All types/signatures cross-checked between Interfaces blocks (api.js names, RAGService dict shapes, Settings fields).
```
