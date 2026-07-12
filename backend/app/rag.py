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
