import pytest

from src.config import Settings
from src.generation import ExtractiveGenerator, check_citations, create_generator, extract_citations
from src.retrieval import RetrievedChunk


def test_extracts_multiple_and_comma_separated_citations():
    answer = "No [technical-incidents]. Never [privacy-data, account-mfa] [privacy-data]."
    assert extract_citations(answer) == ["technical-incidents", "privacy-data", "account-mfa"]


def test_normalizes_unicode_dashes_and_fullwidth_brackets():
    assert extract_citations("Lost device [account‑mfa]") == ["account-mfa"]
    assert extract_citations("Deadline 【programme-extensions】") == ["programme-extensions"]


def test_citations_are_case_insensitive():
    # Seen in a live gpt-oss run: capitalized ID plus a non-breaking hyphen.
    check = check_citations("Send the invoice number. [Billing‑refunds]", ["billing-refunds"])
    assert check.valid and check.cited == ["billing-refunds"]


def test_fabricated_citation_is_rejected():
    check = check_citations("Refunds are immediate. [executive-exception]", ["billing-refunds"])
    assert not check.valid and check.unknown == ["executive-exception"]


def test_missing_citation_is_rejected():
    assert not check_citations("Support never asks for a passport scan.", ["account-mfa"]).valid


def test_citation_without_answer_text_is_rejected():
    assert not check_citations(" [billing-refunds] ", ["billing-refunds"]).valid


def test_valid_citation_reports_unused_sources():
    check = check_citations("Three business days. [billing-refunds]", ["invoice-corrections", "billing-refunds"])
    assert check.valid and check.unused == ["invoice-corrections"]


def test_extractive_generator_cites_best_chunk():
    chunk = RetrievedChunk(chunk_id="a-0", document_id="a", title="A", chunk_index=0, text="Fact.", score=0.9, rank=1)
    assert ExtractiveGenerator().generate("q", [chunk]) == "Fact. [a]"


def test_no_key_falls_back_to_extractive(settings: Settings):
    assert create_generator(settings).mode == "extractive"


def test_llm_mode_without_key_fails_loudly(settings: Settings):
    from dataclasses import replace

    with pytest.raises(RuntimeError):
        create_generator(replace(settings, generation="llm"))
