from src.evaluation import EvalCase, answer_relevance, literal_faithfulness, score_case, summarize
from src.pipeline import AnswerStatus, RAGAnswer
from src.retrieval import RetrievedChunk


def _chunk(doc: str, rank: int, text: str = "Each reset link expires after 20 minutes.") -> RetrievedChunk:
    return RetrievedChunk(chunk_id=f"{doc}-0", document_id=doc, title="T", chunk_index=0, text=text, score=0.5, rank=rank)


def test_relevance_normalizes_case_markdown_and_dashes():
    assert answer_relevance("It expires after **20‑minutes**? no: 20 Minutes.", ["20 minutes"]) == 1.0
    assert answer_relevance("Send the invoice number.", ["invoice number", "payment references"]) == 0.5


def test_faithfulness_is_literal_or_needs_review():
    evidence = [_chunk("account-password", 1)]
    assert literal_faithfulness("Each reset link expires after 20 minutes. [account-password]", evidence) is True
    assert literal_faithfulness("The link is valid for twenty minutes. [account-password]", evidence) is None


def _result(status: AnswerStatus, answer: str, cited: list[str], evidence: list[RetrievedChunk]) -> RAGAnswer:
    from src.generation import check_citations

    return RAGAnswer(
        question="q", answer=answer, status=status, generation_mode="test", candidates=evidence, evidence=evidence,
        citations=check_citations(answer, [c.document_id for c in evidence]) if cited else None,
    )


def test_metrics_for_supported_and_unsupported_cases():
    supported = EvalCase(id="s", question="q", expected_sources=["account-password"], required_terms=["20 minutes"], should_abstain=False)
    unsupported = EvalCase(id="u", question="q", expected_sources=[], required_terms=[], should_abstain=True)
    ranking = [_chunk("account-mfa", 1), _chunk("account-password", 2), _chunk("billing-refunds", 3)]

    answered = _result(AnswerStatus.ANSWERED, "Each reset link expires after 20 minutes. [account-password]", ["account-password"], ranking[1:2])
    abstained = _result(AnswerStatus.NO_EVIDENCE, "I do not know from the knowledge base.", [], [])

    results = [score_case(supported, answered, ranking), score_case(unsupported, abstained, ranking)]
    summary = summarize(results)

    assert summary["recall@1"] == 0.0 and summary["recall@3"] == 1.0
    assert summary["mrr@3"] == 0.5
    assert summary["answer_relevance_literal"] == 1.0
    assert summary["citation_correctness"] == 1.0
    assert summary["faithfulness"] == 1.0
    assert summary["decision_accuracy"] == 1.0


def test_false_abstention_scores_zero():
    case = EvalCase(id="s", question="q", expected_sources=["a"], required_terms=["x"], should_abstain=False)
    blocked = _result(AnswerStatus.CITATION_BLOCKED, "I do not know from the knowledge base.", [], [])
    scored = score_case(case, blocked, [_chunk("a", 1)])
    assert not scored.decision_correct and scored.relevance == 0.0 and scored.citation_correct is False
