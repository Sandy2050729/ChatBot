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
