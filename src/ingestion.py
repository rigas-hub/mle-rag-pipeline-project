"""Load Markdown sources, split them into paragraph chunks, and build the Qdrant index."""

import uuid
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.config import Settings


class SourceDocument(BaseModel):
    document_id: str  # file stem, e.g. "billing-refunds"; also the citation ID
    title: str
    text: str


class Chunk(BaseModel):
    chunk_id: str  # f"{document_id}-{chunk_index}"
    document_id: str
    title: str
    chunk_index: int  # 0-based paragraph position inside the document
    text: str


def load_documents(knowledge_base_dir: Path) -> list[SourceDocument]:
    """Read every Markdown file; the first line must be the `# Title` heading."""
    documents = []
    for path in sorted(knowledge_base_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        first_line, _, body = text.partition("\n")
        if not first_line.startswith("# "):
            raise ValueError(f"{path.name}: expected a '# Title' heading on the first line")
        documents.append(
            SourceDocument(
                document_id=path.stem,
                title=first_line.removeprefix("# ").strip(),
                text=body.strip(),
            )
        )
    if not documents:
        raise FileNotFoundError(f"No Markdown sources found in {knowledge_base_dir}")
    return documents


def chunk_document(document: SourceDocument) -> list[Chunk]:
    """One chunk per paragraph (blank-line separated), without overlap.

    Every source paragraph states one self-contained policy rule of 24-43 words,
    so paragraphs are kept whole. Hard line wraps inside a paragraph are joined.
    The heading is stored as metadata (`title`), not embedded with the text.
    """
    paragraphs = [p.replace("\n", " ").strip() for p in document.text.split("\n\n") if p.strip()]
    return [
        Chunk(
            chunk_id=f"{document.document_id}-{index}",
            document_id=document.document_id,
            title=document.title,
            chunk_index=index,
            text=paragraph,
        )
        for index, paragraph in enumerate(paragraphs)
    ]


def chunk_documents(documents: list[SourceDocument]) -> list[Chunk]:
    return [chunk for document in documents for chunk in chunk_document(document)]


def load_embeddings(settings: Settings) -> Embeddings:
    """Local Sentence Transformers model on CPU with normalized vectors (cosine)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    model_kwargs: dict = {"device": "cpu"}
    if settings.embedding_revision:
        model_kwargs["revision"] = settings.embedding_revision
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs=model_kwargs,
        encode_kwargs={"normalize_embeddings": True},
    )


def _point_id(chunk_id: str) -> str:
    """Stable Qdrant point ID, so rebuilding the index yields identical IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"northstar-kb/{chunk_id}"))


def build_vector_store(
    chunks: list[Chunk],
    embeddings: Embeddings,
    collection_name: str = "northstar-kb",
    index_path: Path | None = None,
) -> QdrantVectorStore:
    """(Re)create a Qdrant collection from the chunks.

    `index_path=None` uses Qdrant's in-memory local mode; otherwise the
    collection is persisted on disk at that path and recreated from scratch.
    """
    client = QdrantClient(location=":memory:") if index_path is None else QdrantClient(path=str(index_path))
    dimension = len(embeddings.embed_query("dimension probe"))
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name, vectors_config=VectorParams(size=dimension, distance=Distance.COSINE)
    )
    store = QdrantVectorStore(client=client, collection_name=collection_name, embedding=embeddings)
    store.add_documents(
        [
            Document(page_content=chunk.text, metadata=chunk.model_dump(exclude={"text"}))
            for chunk in chunks
        ],
        ids=[_point_id(chunk.chunk_id) for chunk in chunks],
    )
    return store


def open_vector_store(settings: Settings, embeddings: Embeddings) -> QdrantVectorStore:
    """Reuse a persisted index if one exists, otherwise build it from the sources."""
    if settings.index_path is not None and settings.index_path.exists():
        client = QdrantClient(path=str(settings.index_path))
        if client.collection_exists(settings.collection_name):
            return QdrantVectorStore(
                client=client, collection_name=settings.collection_name, embedding=embeddings
            )
        client.close()
    chunks = chunk_documents(load_documents(settings.knowledge_base_dir))
    return build_vector_store(chunks, embeddings, settings.collection_name, settings.index_path)
