"""Top-k vector retrieval and the evidence threshold."""

from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    chunk_index: int
    text: str
    score: float  # cosine similarity
    rank: int  # 1-based position in the top-k list


class Retriever:
    def __init__(self, vector_store: QdrantVectorStore, top_k: int = 3) -> None:
        self.vector_store = vector_store
        self.top_k = top_k

    def search(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        """Top-k chunks with their metadata and cosine scores, best first."""
        hits = self.vector_store.similarity_search_with_score(question, k=k or self.top_k)
        return [
            RetrievedChunk(**document.metadata, text=document.page_content, score=float(score), rank=rank)
            for rank, (document, score) in enumerate(hits, start=1)
        ]


def apply_threshold(chunks: list[RetrievedChunk], threshold: float) -> list[RetrievedChunk]:
    """Keep every chunk (not only the best one) whose score reaches the threshold."""
    return [chunk for chunk in chunks if chunk.score > 0 and chunk.score >= threshold]
