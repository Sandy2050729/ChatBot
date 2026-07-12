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
