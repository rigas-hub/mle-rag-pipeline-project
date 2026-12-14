"""Shared fixtures. Unit tests use a lexical hashing embedder: offline, fast, deterministic."""

import hashlib
import math
import re

import pytest
from langchain_core.embeddings import Embeddings

from src.config import PROJECT_ROOT, Settings
from src.generation import ExtractiveGenerator
from src.ingestion import build_vector_store, chunk_documents, load_documents
from src.pipeline import RAGPipeline
from src.retrieval import Retriever

STOPWORDS = {"a", "an", "the", "is", "are", "to", "of", "and", "or", "in", "on", "for", "i", "my", "do", "can", "what", "how", "should", "be"}


class HashEmbeddings(Embeddings):
    """Bag-of-words vectors hashed into a fixed dimension (test-only, not semantic)."""

    dimension = 512

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token not in STOPWORDS:
                vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never use developer credentials in tests."""
    for name in ("GROQ_API_KEY", "MISTRAL_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY",
                 "RAG_THRESHOLD", "RAG_TOP_K", "RAG_INDEX_PATH", "RAG_GENERATION", "LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings.from_env(PROJECT_ROOT, use_dotenv=False)


@pytest.fixture(scope="session")
def chunks(settings: Settings):
    return chunk_documents(load_documents(settings.knowledge_base_dir))


@pytest.fixture
def lexical_pipeline(chunks):
    store = build_vector_store(chunks, HashEmbeddings())
    # Lexical scores are not calibrated like MiniLM; 0.25 is a test-only threshold.
    pipeline = RAGPipeline(Retriever(store, top_k=3), ExtractiveGenerator(), threshold=0.25)
    yield pipeline
    pipeline.close()
