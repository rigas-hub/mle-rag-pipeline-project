"""Runtime settings, read from environment variables (and `.env`)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned so that scores (and therefore the calibrated threshold) are reproducible.
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# Selected on data/evaluation/calibration.json, see reports/evaluation_report.md §5.
DEFAULT_TOP_K = 3
DEFAULT_THRESHOLD = 0.40

GENERATION_MODES = ("auto", "llm", "extractive")


@dataclass(frozen=True)
class Settings:
    knowledge_base_dir: Path
    evaluation_dir: Path
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str | None = DEFAULT_EMBEDDING_REVISION
    top_k: int = DEFAULT_TOP_K
    threshold: float = DEFAULT_THRESHOLD
    index_path: Path | None = None  # None = in-memory index, rebuilt on every start
    collection_name: str = "northstar-kb"
    llm_provider: str = "groq"
    # auto = LLM if the provider key is set, otherwise deterministic extractive
    generation: str = "auto"

    @classmethod
    def from_env(cls, root: Path = PROJECT_ROOT, use_dotenv: bool = True) -> "Settings":
        if use_dotenv:
            load_dotenv(root / ".env")

        model = os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
        revision = os.getenv("EMBEDDING_REVISION", "").strip() or None
        if revision is None and model == DEFAULT_EMBEDDING_MODEL:
            revision = DEFAULT_EMBEDDING_REVISION

        index_path = os.getenv("RAG_INDEX_PATH", "").strip()
        generation = os.getenv("RAG_GENERATION", "auto").strip().lower() or "auto"
        if generation not in GENERATION_MODES:
            raise ValueError(f"RAG_GENERATION must be one of {GENERATION_MODES}, got {generation!r}")

        return cls(
            knowledge_base_dir=root / "data" / "knowledge_base",
            evaluation_dir=root / "data" / "evaluation",
            embedding_model=model,
            embedding_revision=revision,
            top_k=int(os.getenv("RAG_TOP_K", "").strip() or DEFAULT_TOP_K),
            threshold=float(os.getenv("RAG_THRESHOLD", "").strip() or DEFAULT_THRESHOLD),
            index_path=(root / index_path) if index_path else None,
            llm_provider=os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq",
            generation=generation,
        )
