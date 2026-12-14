"""Command-line interface: `uv run python -m src <command>`."""

import dataclasses
import textwrap
from collections import Counter
from pathlib import Path

import click

from src.config import PROJECT_ROOT, Settings
from src.evaluation import (
    aggregate_runs,
    evaluate_cases,
    load_cases,
    render_markdown,
    settings_record,
    summarize,
    threshold_sweep,
    write_run_json,
)
from src.generation import ExtractiveGenerator
from src.ingestion import build_vector_store, chunk_documents, load_documents, load_embeddings
from src.pipeline import RAGPipeline

SWEEP_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def _settings(extractive: bool, **overrides) -> Settings:
    settings = Settings.from_env()
    if extractive:
        overrides["generation"] = "extractive"
    return dataclasses.replace(settings, **{k: v for k, v in overrides.items() if v is not None})


def _wrap(text: str, indent: int = 4) -> str:
    return textwrap.fill(text, width=100, initial_indent=" " * indent, subsequent_indent=" " * indent)


@click.group()
def cli() -> None:
    """Northstar support RAG pipeline."""


@cli.command("build-index")
@click.option("--path", "index_path", type=click.Path(path_type=Path), default=None,
              help="Persist the Qdrant collection here (default: RAG_INDEX_PATH, else in-memory).")
def build_index(index_path: Path | None) -> None:
    """Rebuild the vector index from data/knowledge_base and show a chunk summary."""
    settings = _settings(False, index_path=index_path)
    documents = load_documents(settings.knowledge_base_dir)
    chunks = chunk_documents(documents)
    store = build_vector_store(chunks, load_embeddings(settings), settings.collection_name, settings.index_path)
    stored = store.client.count(settings.collection_name, exact=True).count
    store.client.close()

    click.echo(f"Documents: {len(documents)}   chunks: {len(chunks)}   points stored: {stored}")
    click.echo(f"Embedding: {settings.embedding_model} @ {settings.embedding_revision}")
    click.echo(f"Index:     {settings.index_path or 'in-memory (not persisted)'}, collection '{settings.collection_name}', cosine")
    for document_id, count in Counter(c.document_id for c in chunks).items():
        click.echo(f"  {document_id:<28} {count} chunks")
    sample = chunks[0]
    click.echo("\nSample chunk:")
    click.echo(f"  metadata: {sample.model_dump(exclude={'text'})}")
    click.echo(_wrap(sample.text))


@cli.command()
@click.argument("question")
@click.option("--extractive", is_flag=True, help="Force the deterministic no-LLM generator.")
def ask(question: str, extractive: bool) -> None:
    """Answer one question with citations, or abstain."""
    with RAGPipeline.from_settings(_settings(extractive)) as pipeline:
        result = pipeline.answer(question)
    click.echo(f"status:     {result.status}  ({result.generation_mode})")
    click.echo("candidates: " + ", ".join(f"{c.chunk_id} ({c.score:.3f})" for c in result.candidates))
    click.echo(f"evidence:   {[c.chunk_id for c in result.evidence] or 'none above threshold'}")
    for event in result.safety_events:
        click.echo(f"safety:     {event}")
    if result.block_reason:
        click.echo(f"blocked:    {result.block_reason}")
    click.echo("answer:")
    click.echo(_wrap(result.answer))


@cli.command()
@click.option("--extractive", is_flag=True, help="Force the deterministic no-LLM generator.")
def calibrate(extractive: bool) -> None:
    """Threshold sweep and full-pipeline run on calibration.json (use this, not questions.json, to tune)."""
    settings = _settings(extractive)
    with RAGPipeline.from_settings(settings) as pipeline:
        _calibrate(settings, pipeline)


def _calibrate(settings: Settings, pipeline: RAGPipeline) -> None:
    cases = load_cases(settings.evaluation_dir / "calibration.json")

    click.echo("threshold | HitRate (supported) | abstain accuracy (unsupported)")
    for row in threshold_sweep(pipeline.retriever, cases, SWEEP_THRESHOLDS):
        marker = "  <- current" if abs(row["threshold"] - settings.threshold) < 1e-9 else ""
        click.echo(f"   {row['threshold']:.2f}   |        {row['hit_rate']:.2f}         |        {row['abstain_accuracy']:.2f}{marker}")

    pause = 0.0 if isinstance(pipeline.generator, ExtractiveGenerator) else 4.0
    results = evaluate_cases(pipeline, cases, pause_seconds=pause)
    click.echo(f"\nFull pipeline at threshold {settings.threshold:.2f} ({pipeline.generator.mode}):")
    for r in results:
        click.echo(f"  {'OK ' if r.decision_correct else 'ERR'} {r.id}  {r.status:<16} {r.question}")
    click.echo(f"Decision accuracy: {summarize(results)['decision_accuracy']:.3f}")


@cli.command()
@click.option("--set", "case_set", type=click.Choice(["questions", "calibration"]), default="questions", show_default=True)
@click.option("--extractive", is_flag=True, help="Force the deterministic no-LLM generator.")
@click.option("--runs", default=1, show_default=True, help="Repeat live runs to measure variance.")
@click.option("--pause", type=float, default=None, help="Seconds between questions (default 4 for LLM, 0 otherwise).")
@click.option("--output-dir", type=click.Path(path_type=Path), default=PROJECT_ROOT / "reports" / "runs", show_default=True)
@click.option("--markdown", type=click.Path(path_type=Path), default=PROJECT_ROOT / "reports" / "evaluation_results.md", show_default=True)
def evaluate(case_set: str, extractive: bool, runs: int, pause: float | None, output_dir: Path, markdown: Path) -> None:
    """Run every case through the end-to-end pipeline and write JSON + Markdown results."""
    settings = _settings(extractive)
    with RAGPipeline.from_settings(settings) as pipeline:
        _evaluate(settings, pipeline, case_set, runs, pause, output_dir, markdown)


def _evaluate(settings: Settings, pipeline: RAGPipeline, case_set: str, runs: int,
              pause: float | None, output_dir: Path, markdown: Path) -> None:
    cases = load_cases(settings.evaluation_dir / f"{case_set}.json")
    is_llm = not isinstance(pipeline.generator, ExtractiveGenerator)
    if not is_llm and runs > 1:
        click.echo("Extractive mode is deterministic; running once.")
        runs = 1
    pause = pause if pause is not None else (4.0 if is_llm else 0.0)

    all_results, summaries = [], []
    for run in range(1, runs + 1):
        click.echo(f"Run {run}/{runs} ({pipeline.generator.mode}) ...")
        results = evaluate_cases(pipeline, cases, pause_seconds=pause)
        all_results.append(results)
        summaries.append(summarize(results))
        click.echo(f"  decision accuracy {summaries[-1]['decision_accuracy']:.3f}")

    calibration = load_cases(settings.evaluation_dir / "calibration.json")
    sweep = threshold_sweep(pipeline.retriever, calibration, SWEEP_THRESHOLDS)
    config = settings_record(settings, pipeline.generator.mode)
    payload = {
        "case_set": case_set,
        "config": config,
        "aggregate": aggregate_runs(summaries),
        "runs": [
            {"summary": s, "results": [r.model_dump(mode="json") for r in rs]}
            for s, rs in zip(summaries, all_results)
        ],
        "calibration_threshold_sweep": sweep,
    }
    label = f"{case_set}-{'llm' if is_llm else 'extractive'}"
    json_path = write_run_json(payload, output_dir, label)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(render_markdown(config, all_results, summaries, sweep, f"{case_set}.json"), encoding="utf-8")

    s = summaries[0]
    click.echo(
        f"\nrecall@3 {s['recall@3']:.3f} | MRR@3 {s['mrr@3']:.3f} | relevance {s['answer_relevance_literal']:.3f} | "
        f"citations {s['citation_correctness']:.3f} | faithfulness {s['faithfulness'] if s['faithfulness'] is not None else 'n/a'} "
        f"({s['faithfulness_needs_review']} need review) | decision accuracy {s['decision_accuracy']:.3f}"
    )
    click.echo(f"Wrote {json_path}\nWrote {markdown}")
