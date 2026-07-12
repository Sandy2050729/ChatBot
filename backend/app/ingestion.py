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
