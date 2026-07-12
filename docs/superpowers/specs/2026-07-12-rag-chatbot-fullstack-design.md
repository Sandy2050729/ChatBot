# RAG Chatbot — Bug Fixes + Full-Stack App (Design)

**Date:** 2026-07-12
**Status:** Approved

## Goal

Turn the notebook RAG prototype into a resume-ready full-stack application: a FastAPI
backend exposing the RAG pipeline as a REST API, and a React chat frontend. Supports
PDF upload and MySQL table ingestion; answers questions with Groq's
`llama-3.1-8b-instant`, citing retrieved sources.

## Context

The current project is a Jupyter notebook (`notebook/document.ipynb`) implementing:
PDF/MySQL loading → chunking (RecursiveCharacterTextSplitter, 1000/200) →
embeddings (sentence-transformers `all-MiniLM-L6-v2`, 384-dim) → ChromaDB persisted
at `data/vector_store/` → retrieval → Groq LLM answer. `main.py` is a placeholder.

## Bug Fixes

1. **Duplicate-insert bug:** In the notebook's `VectorStore.add_documents`,
   `collection.add()` is called inside the per-document loop with the growing batch
   lists, so documents are inserted multiple times (store count jumped 46→50 when
   adding 4 docs; retrieval returns the same row 3–4×). Fix: build batches fully,
   call `add()` exactly once after the loop.
2. **Polluted vector store:** Existing `data/vector_store/` contains those
   duplicates. Delete it; the app rebuilds a clean store. Add a
   `DELETE /api/documents` reset endpoint and a UI reset button.
3. **Misc:** Fix `RAGRetriver` → `RAGRetriever` naming, deduplicate
   `requirements.txt` entries, dedupe retrieval results by content before building
   the LLM context.
4. **Secret hygiene:** A Groq API key was previously committed ("Adding api key" /
   "Removing APi Key" commits). Git history retains it. README documents that the
   old key must be revoked. New key lives only in `.env` (gitignored);
   `.env.example` is committed.

## Architecture

```
ChatBot/
├─ backend/
│  ├─ app/
│  │  ├─ main.py          # FastAPI app, CORS, startup wiring
│  │  ├─ config.py        # pydantic-settings from .env
│  │  ├─ ingestion.py     # PDF (PyMuPDF) + SQL loaders, chunking
│  │  ├─ embeddings.py    # EmbeddingManager (sentence-transformers)
│  │  ├─ vectorstore.py   # VectorStore (ChromaDB, bug fixed)
│  │  ├─ rag.py           # RAGRetriever + Groq LLM answer generation
│  │  └─ routes.py        # API endpoints
│  └─ tests/              # pytest (fake embeddings, no model downloads)
├─ frontend/               # React + Vite chat UI
│  └─ src/...
├─ data/vector_store/      # ChromaDB persistence (gitignored, rebuilt)
├─ notebook/               # kept as exploration record
└─ README.md               # rewritten: architecture, setup, features
```

Backend components are singletons created at app startup. Config via `.env`:
`GROQ_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`,
`VECTOR_STORE_DIR`, `TOP_K` defaults.

## API

| Endpoint | Request | Response |
|---|---|---|
| `POST /api/upload` | multipart PDF file(s) | `{files: [...], chunks_added}` |
| `POST /api/ingest/sql` | `{connection_string}` | `{tables: [...], chunks_added}` |
| `POST /api/chat` | `{message, top_k?}` | `{answer, sources: [{content, metadata, similarity}]}` |
| `GET /api/stats` | — | `{document_count, embedding_model, llm_model}` |
| `DELETE /api/documents` | — | `{status: "reset"}` |

Error handling: proper HTTP codes with human-readable detail — 503 if
`GROQ_API_KEY` missing, 502/400 with clear message if SQL database unreachable,
400 for non-PDF uploads, empty-store chat returns an answer explaining no
documents are ingested yet.

## Frontend

React + Vite, handwritten CSS (no UI library), dark-friendly modern styling.

- **Chat page:** message bubbles, typing indicator while awaiting response, and an
  expandable "Sources" section under each assistant message showing retrieved
  chunks with similarity scores.
- **Sidebar:** drag-and-drop PDF upload with progress/result feedback, optional
  MySQL connection form (connection string input), knowledge-base stats
  (document count, models), reset-knowledge-base button with confirmation.

## Testing

- **pytest (backend/tests):** chunking behavior; vector store add/query using fake
  deterministic embeddings (no network/model downloads); verification that adding
  N documents yields exactly N store entries (regression test for the duplicate
  bug); retrieval dedup logic.
- **End-to-end manual verification:** run backend (`uvicorn`) + frontend
  (`npm run dev`), upload a real PDF, chat with the user's Groq key in `.env`,
  confirm answer + sources render. MySQL path verified for error handling only
  (no local DB available).

## Out of Scope

- Docker/CI, streaming responses, auth, chat history persistence, multi-user
  support. The notebook is not modified.
