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
