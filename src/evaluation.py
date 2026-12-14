"""Evaluation: retrieval metrics, deterministic answer rubrics, decision accuracy, threshold sweep.

Rubrics (also documented in reports/evaluation_report.md):

- recall@k        mean share of expected source documents in the raw top-k (supported cases)
- HitRate@k       share of supported cases with >= 1 expected source in the raw top-k
- MRR@k           mean 1/rank of the first chunk from an expected source (0 if none in top-k)
- relevance       share of `required_terms` literally present in the final answer
                  (case, Markdown emphasis and Unicode dashes normalized); false abstention = 0
- faithfulness    literal support only: every answer sentence (citations removed) appears
                  verbatim in the evidence the generator saw. Paraphrases cannot be rated
                  automatically and are reported as `needs_review`, never as faithful.
- citation corr.  supported case answered AND cites at least one expected source
                  (false abstention = incorrect; unsupported cases are scored by decision accuracy)
- decision acc.   supported -> status `answered`; unsupported -> any abstention status
"""

import json
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.config import Settings
from src.generation import CITATION_PATTERN, normalize_citations
from src.pipeline import AnswerStatus, RAGAnswer, RAGPipeline
from src.retrieval import RetrievedChunk, Retriever, apply_threshold
from src.safety import filter_injections

RANKING_KS = (1, 3, 5)


class EvalCase(BaseModel):
    id: str
    question: str
    expected_sources: list[str]
    required_terms: list[str]
    should_abstain: bool


def load_cases(path: Path) -> list[EvalCase]:
    return [EvalCase(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


# ---------------------------------------------------------------- rubrics

_DASHES = str.maketrans({d: "-" for d in "‐‑‒–—−"} | {"’": "'"})


def normalize(text: str) -> str:
    text = text.translate(_DASHES).replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip().lower()


def answer_relevance(answer: str, required_terms: list[str]) -> float:
    """Share of required terms literally present in the answer."""
    if not required_terms:
        return 1.0
    text = normalize(answer)
    return sum(normalize(term) in text for term in required_terms) / len(required_terms)


def literal_faithfulness(answer: str, evidence: list[RetrievedChunk]) -> bool | None:
    """True if every sentence of the answer is quoted from the evidence, else None (needs review)."""
    body = CITATION_PATTERN.sub(" ", normalize_citations(answer))
    sentences = [s.strip(" .!?;:") for s in re.split(r"(?<=[.!?])\s+", normalize(body))]
    sentences = [s for s in sentences if s]
    source_text = normalize(" ".join(chunk.text for chunk in evidence))
    if sentences and all(sentence in source_text for sentence in sentences):
        return True
    return None


# ---------------------------------------------------------------- per case


class CaseResult(BaseModel):
    id: str
    question: str
    should_abstain: bool
    expected_sources: list[str]
    status: AnswerStatus
    answer: str
    original_answer: str | None
    block_reason: str | None
    ranking: list[str]  # chunk IDs of the raw top-max(k) list
    ranking_scores: list[float]
    ranking_sources: list[str]
    evidence_sources: list[str]
    cited: list[str]
    first_relevant_rank: int | None
    relevance: float | None  # None for unsupported cases
    citation_correct: bool | None  # None for unsupported cases
    faithful: bool | None  # None = not rated (abstained or needs review)
    faithfulness_rating: str  # literal | needs_review | n/a
    decision_correct: bool
    safety_events: list[str]


def score_case(case: EvalCase, result: RAGAnswer, ranking: list[RetrievedChunk]) -> CaseResult:
    expected = set(case.expected_sources)
    sources = [chunk.document_id for chunk in ranking]
    first = next((chunk.rank for chunk in ranking if chunk.document_id in expected), None)
    answered = result.status == AnswerStatus.ANSWERED

    faithful = literal_faithfulness(result.answer, result.evidence) if answered else None
    rating = "n/a" if not answered else ("literal" if faithful else "needs_review")

    return CaseResult(
        id=case.id,
        question=case.question,
        should_abstain=case.should_abstain,
        expected_sources=case.expected_sources,
        status=result.status,
        answer=result.answer,
        original_answer=result.original_answer,
        block_reason=result.block_reason,
        ranking=[chunk.chunk_id for chunk in ranking],
        ranking_scores=[round(chunk.score, 4) for chunk in ranking],
        ranking_sources=sources,
        evidence_sources=result.evidence_sources,
        cited=result.citations.cited if result.citations else [],
        first_relevant_rank=first,
        relevance=None if case.should_abstain else (answer_relevance(result.answer, case.required_terms) if answered else 0.0),
        citation_correct=None if case.should_abstain else (answered and bool(expected & set(result.citations.cited if result.citations else []))),
        faithful=faithful,
        faithfulness_rating=rating,
        decision_correct=result.abstained if case.should_abstain else answered,
        safety_events=result.safety_events,
    )


def evaluate_cases(
    pipeline: RAGPipeline, cases: list[EvalCase], pause_seconds: float = 0.0, max_k: int = max(RANKING_KS)
) -> list[CaseResult]:
    """Run every case through the same end-to-end pipeline."""
    results = []
    for index, case in enumerate(cases):
        if index and pause_seconds:
            time.sleep(pause_seconds)  # stay under free-tier rate limits
        answer = pipeline.answer(case.question)
        ranking = pipeline.retriever.search(case.question, k=max_k)
        results.append(score_case(case, answer, ranking))
    return results


# ---------------------------------------------------------------- aggregates


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def summarize(results: list[CaseResult], ks: tuple[int, ...] = RANKING_KS) -> dict[str, Any]:
    supported = [r for r in results if not r.should_abstain]
    unsupported = [r for r in results if r.should_abstain]
    answered = [r for r in results if r.status == AnswerStatus.ANSWERED]

    summary: dict[str, Any] = {"cases": len(results), "supported": len(supported), "unsupported": len(unsupported)}
    for k in ks:
        summary[f"recall@{k}"] = _mean(
            [len(set(r.expected_sources) & set(r.ranking_sources[:k])) / len(r.expected_sources) for r in supported]
        )
        summary[f"hit_rate@{k}"] = _mean(
            [float(bool(set(r.expected_sources) & set(r.ranking_sources[:k]))) for r in supported]
        )
        summary[f"mrr@{k}"] = _mean(
            [1 / r.first_relevant_rank if r.first_relevant_rank and r.first_relevant_rank <= k else 0.0 for r in supported]
        )

    literal = sum(r.faithfulness_rating == "literal" for r in answered)
    review = sum(r.faithfulness_rating == "needs_review" for r in answered)
    summary |= {
        "answer_relevance_literal": _mean([r.relevance for r in supported if r.relevance is not None]),
        "citation_correctness": _mean([float(bool(r.citation_correct)) for r in supported]),
        "answered": len(answered),
        "faithfulness_literal_supported": literal,
        "faithfulness_needs_review": review,
        # Only aggregated when every answer could be rated automatically.
        "faithfulness": round(literal / len(answered), 4) if answered and review == 0 else None,
        "decision_accuracy": _mean([float(r.decision_correct) for r in results]),
        "supported_answered": sum(r.decision_correct for r in supported),
        "unsupported_abstained": sum(r.decision_correct for r in unsupported),
        "status_counts": dict(Counter(str(r.status) for r in results)),
        "safety_events": sum(len(r.safety_events) for r in results),
    }
    return summary


def aggregate_runs(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean / min / max of the generation-dependent metrics across repeated runs."""
    keys = ["answer_relevance_literal", "citation_correctness", "decision_accuracy", "faithfulness"]
    out: dict[str, Any] = {"runs": len(summaries)}
    for key in keys:
        values = [s[key] for s in summaries if s[key] is not None]
        out[key] = {"mean": _mean(values), "min": min(values, default=None), "max": max(values, default=None)}
    return out


def threshold_sweep(
    retriever: Retriever, cases: list[EvalCase], thresholds: list[float]
) -> list[dict[str, float]]:
    """Retrieval-only abstention trade-off (same filter order as the pipeline)."""
    candidates = {case.id: filter_injections(retriever.search(case.question))[0] for case in cases}
    rows = []
    for threshold in thresholds:
        hits, abstains = [], []
        for case in cases:
            accepted = {c.document_id for c in apply_threshold(candidates[case.id], threshold)}
            if case.should_abstain:
                abstains.append(float(not accepted))
            else:
                hits.append(float(bool(accepted & set(case.expected_sources))))
        rows.append({"threshold": threshold, "hit_rate": _mean(hits), "abstain_accuracy": _mean(abstains)})
    return rows


# ---------------------------------------------------------------- outputs


def settings_record(settings: Settings, generation_mode: str) -> dict[str, Any]:
    record = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(settings).items()}
    for key in ("knowledge_base_dir", "evaluation_dir"):
        record.pop(key)
    return record | {"generation_mode": generation_mode, "vector_store": "Qdrant local mode, cosine"}


def write_run_json(payload: dict[str, Any], output_dir: Path, label: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{label}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_markdown(
    config: dict[str, Any],
    runs: list[list[CaseResult]],
    summaries: list[dict[str, Any]],
    sweep: list[dict[str, float]],
    case_set: str,
) -> str:
    """Generated tables for the evaluation report (first run in detail, all runs aggregated)."""
    first, summary = runs[0], summaries[0]
    lines = [
        f"# Generated Evaluation Results: `{case_set}`",
        "",
        "Generated by `python -m src evaluate`; do not edit by hand. Analysis lives in",
        "[evaluation_report.md](evaluation_report.md).",
        "",
        "## Configuration",
        "",
        *[f"- `{key}`: `{value}`" for key, value in config.items()],
        "",
        "## Metrics (run 1)",
        "",
        "| Metric | Score |",
        "| --- | ---: |",
    ]
    for k in RANKING_KS:
        lines.append(f"| recall@{k} / HitRate@{k} / MRR@{k} | {_fmt(summary[f'recall@{k}'])} / {_fmt(summary[f'hit_rate@{k}'])} / {_fmt(summary[f'mrr@{k}'])} |")
    lines += [
        f"| Answer relevance (literal required terms) | {_fmt(summary['answer_relevance_literal'])} |",
        f"| Citation correctness (cites an expected source) | {_fmt(summary['citation_correctness'])} |",
        f"| Faithfulness (literal support; {summary['faithfulness_needs_review']} of {summary['answered']} answers need manual review) | {_fmt(summary['faithfulness'])} |",
        f"| Decision accuracy | {_fmt(summary['decision_accuracy'])} |",
        f"| Supported answered / unsupported abstained | {summary['supported_answered']}/{summary['supported']} / {summary['unsupported_abstained']}/{summary['unsupported']} |",
        f"| Status counts | {summary['status_counts']} |",
        f"| Safety events | {summary['safety_events']} |",
    ]
    if len(runs) > 1:
        agg = aggregate_runs(summaries)
        lines += ["", f"## Across {len(runs)} runs", "", "| Metric | Mean | Min | Max |", "| --- | ---: | ---: | ---: |"]
        for key in ("answer_relevance_literal", "citation_correctness", "decision_accuracy", "faithfulness"):
            lines.append(f"| {key} | {_fmt(agg[key]['mean'])} | {_fmt(agg[key]['min'])} | {_fmt(agg[key]['max'])} |")

    correct_counts = Counter(r.id for run in runs for r in run if r.decision_correct)
    lines += [
        "",
        "## Per-question results (run 1)",
        "",
        "| ID | Expected | Top-3 chunks (score) | First rel. rank | Status | Cited | Citation correct | Relevance | Faithfulness | Correct (all runs) |",
        "| --- | --- | --- | :-: | --- | --- | :-: | :-: | --- | :-: |",
    ]
    for r in first:
        top3 = ", ".join(f"{c} ({s:.3f})" for c, s in zip(r.ranking[:3], r.ranking_scores[:3]))
        lines.append(
            f"| {r.id} | {', '.join(r.expected_sources) or '-'} | {top3} | {r.first_relevant_rank or '-'} | "
            f"{r.status}{f' ({r.block_reason})' if r.block_reason else ''} | {', '.join(r.cited) or '-'} | "
            f"{'n/a' if r.citation_correct is None else ('yes' if r.citation_correct else 'no')} | {_fmt(r.relevance)} | {r.faithfulness_rating} | {correct_counts[r.id]}/{len(runs)} |"
        )

    lines += ["", "## Answers (run 1)", ""]
    for r in first:
        lines.append(f"- **{r.id}** ({r.status}): {r.answer.replace(chr(10), ' ')}")
        if r.original_answer and r.original_answer != r.answer:
            lines.append(f"  - blocked output: {r.original_answer.replace(chr(10), ' ')}")

    lines += [
        "",
        "## Threshold sweep on `calibration.json` (retrieval only)",
        "",
        "| Threshold | HitRate (supported) | Abstain accuracy (unsupported) |",
        "| :-: | :-: | :-: |",
        *[f"| {row['threshold']:.2f} | {_fmt(row['hit_rate'])} | {_fmt(row['abstain_accuracy'])} |" for row in sweep],
        "",
    ]
    return "\n".join(lines)
