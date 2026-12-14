"""Integration tests with the real pinned MiniLM model (downloads it on first run).

Skip with: uv run pytest -m "not integration"
"""

import pytest

from src.generation import ExtractiveGenerator
from src.pipeline import AnswerStatus, RAGPipeline

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pipeline(settings):
    with RAGPipeline.from_settings(settings, generator=ExtractiveGenerator()) as p:
        yield p


def test_dense_retrieval_ranks_the_expected_chunk_first(pipeline):
    hits = pipeline.retriever.search("How long does finance need to review a complete duplicate-payment request?")
    assert hits[0].chunk_id == "billing-refunds-1"


def test_calibrated_threshold_abstains_on_unrelated_question(pipeline):
    result = pipeline.answer("Where can I find the cafeteria menu for next week?")
    assert result.status == AnswerStatus.NO_EVIDENCE


def test_calibrated_threshold_keeps_weakest_supported_calibration_case(pipeline):
    result = pipeline.answer("Which payment details must I include when reporting a duplicate charge?")
    assert "billing-refunds" in result.evidence_sources
