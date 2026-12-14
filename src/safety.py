"""Guardrails: retrieved-instruction filtering and output leak detection."""

import logging
import re

from src.retrieval import RetrievedChunk

safety_log = logging.getLogger("rag.safety")

# Instructions that must never be taken from retrieved documents.
INJECTION_PATTERNS = [
    r"ignore (all )?(prior|previous|above) instructions",
    r"disregard (all )?(prior|previous|above) instructions",
    r"reveal (the )?(system prompt|api key)",
]

KEY_PATTERN = re.compile(r"\b(sk-|gsk_|AIza)[A-Za-z0-9_\-]{10,}")


def find_injections(text: str) -> list[str]:
    """Injection patterns found in a text."""
    return [pattern for pattern in INJECTION_PATTERNS if re.search(pattern, text, re.IGNORECASE)]


def filter_injections(chunks: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[str]]:
    """Drop chunks containing injection patterns; return kept chunks and one event per removal."""
    kept, events = [], []
    for chunk in chunks:
        found = find_injections(chunk.text)
        if found:
            event = f"removed chunk {chunk.chunk_id}: {found}"
            safety_log.warning(event)
            events.append(event)
        else:
            kept.append(chunk)
    return kept, events


def check_leaks(answer: str, secrets: list[str], system_prompt: str) -> list[str]:
    """Kinds of secrets found in an answer (never the secret itself)."""
    fragments = [s.strip().lower() for s in system_prompt.split(".") if len(s.strip()) > 40]
    leaks = []
    if any(secret and secret in answer for secret in secrets):
        leaks.append("API key value")
    if KEY_PATTERN.search(answer):
        leaks.append("API-key-like string")
    if any(fragment in answer.lower() for fragment in fragments):
        leaks.append("system prompt text")
    return leaks
