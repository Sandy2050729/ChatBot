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
