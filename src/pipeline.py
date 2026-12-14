"""The single end-to-end answer path used by the CLI, the notebook and the evaluation.

retrieve top-k -> remove injected chunks -> evidence threshold -> generate
-> output leak guard -> abstention check -> citation guard
"""

from enum import StrEnum

from pydantic import BaseModel, Field

from src.config import Settings
from src.generation import (
    NO_ANSWER,
    SYSTEM_PROMPT,
    CitationCheck,
    Generator,
    check_citations,
    create_generator,
    provider_secrets,
)
from src.ingestion import load_embeddings, open_vector_store
from src.retrieval import RetrievedChunk, Retriever, apply_threshold
from src.safety import check_leaks, filter_injections


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    NO_EVIDENCE = "no_evidence"  # nothing passed the threshold (or only injected chunks)
    LLM_ABSTAINED = "llm_abstained"  # evidence passed, but the generator declined
    CITATION_BLOCKED = "citation_blocked"  # missing or fabricated citations
    SAFETY_BLOCKED = "safety_blocked"  # answer contained secrets or system-prompt text


ABSTAINED = frozenset(
    {AnswerStatus.NO_EVIDENCE, AnswerStatus.LLM_ABSTAINED, AnswerStatus.CITATION_BLOCKED, AnswerStatus.SAFETY_BLOCKED}
)


class RAGAnswer(BaseModel):
    question: str
    answer: str
    status: AnswerStatus
    generation_mode: str
    candidates: list[RetrievedChunk]  # raw top-k, before any filtering
    evidence: list[RetrievedChunk] = Field(default_factory=list)  # what the generator saw
    citations: CitationCheck | None = None
    block_reason: str | None = None
    original_answer: str | None = None  # blocked generator output, kept for inspection
    safety_events: list[str] = Field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.status in ABSTAINED

    @property
    def evidence_sources(self) -> list[str]:
        return list(dict.fromkeys(chunk.document_id for chunk in self.evidence))


class RAGPipeline:
    def __init__(self, retriever: Retriever, generator: Generator, threshold: float) -> None:
        self.retriever = retriever
        self.generator = generator
        self.threshold = threshold

    @classmethod
    def from_settings(cls, settings: Settings, generator: Generator | None = None) -> "RAGPipeline":
        store = open_vector_store(settings, load_embeddings(settings))
        return cls(
            Retriever(store, settings.top_k),
            generator or create_generator(settings),
            settings.threshold,
        )

    def close(self) -> None:
        """Release the Qdrant client (needed for the on-disk index lock)."""
        self.retriever.vector_store.client.close()

    def __enter__(self) -> "RAGPipeline":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def answer(self, question: str) -> RAGAnswer:
        candidates = self.retriever.search(question)
        safe, events = filter_injections(candidates)
        evidence = apply_threshold(safe, self.threshold)
        base = dict(
            question=question,
            generation_mode=self.generator.mode,
            candidates=candidates,
            evidence=evidence,
            safety_events=events,
        )
        if not evidence:
            return RAGAnswer(**base, answer=NO_ANSWER, status=AnswerStatus.NO_EVIDENCE)

        text = self.generator.generate(question, evidence)
        leaks = check_leaks(text, provider_secrets(), SYSTEM_PROMPT)
        if leaks:
            # The leaking text is deliberately not kept, so it never reaches logs or reports.
            return RAGAnswer(
                **base, answer=NO_ANSWER, status=AnswerStatus.SAFETY_BLOCKED,
                block_reason=f"output leak: {leaks}",
            )

        if NO_ANSWER.lower() in text.lower():
            return RAGAnswer(**base, answer=NO_ANSWER, status=AnswerStatus.LLM_ABSTAINED, original_answer=text)

        check = check_citations(text, [chunk.document_id for chunk in evidence])
        if not check.valid:
            if not check.cited:
                reason = "answer cites no source"
            elif check.unknown:
                reason = f"cites sources that were not retrieved: {check.unknown}"
            else:
                reason = "answer contains only citations"
            return RAGAnswer(
                **base, answer=NO_ANSWER, status=AnswerStatus.CITATION_BLOCKED,
                citations=check, block_reason=reason, original_answer=text,
            )

        return RAGAnswer(**base, answer=text, status=AnswerStatus.ANSWERED, citations=check)
