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
