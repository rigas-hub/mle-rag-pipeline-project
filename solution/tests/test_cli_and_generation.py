"""CLI lifecycle and provider-contract tests without real API requests."""

import json
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner
from groq import RateLimitError
from langchain_core.exceptions import LangChainException

from solution.rag_project.cli import main
from solution.rag_project.config import Settings
from solution.rag_project.generation import FALLBACK_TEXT, ProviderGenerator
from solution.rag_project.pipeline import RAGPipeline


def test_cli_commands_close_persistent_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VECTOR_STORAGE_PATH", str(tmp_path / "qdrant"))
    runner = CliRunner()
    for _ in range(2):
        result = runner.invoke(main, ["--hash-smoke", "index"])
        assert result.exit_code == 0, result.output
        assert "Indexed" in result.output
        assert "account-mfa: " in result.output
        assert '"document_id": "account-mfa"' in result.output
        assert '"position": 0' in result.output
    result = runner.invoke(
        main, ["--hash-smoke", "evaluate", "--output", str(tmp_path / "report.md")]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "report.json").is_file()
    trace = json.loads((tmp_path / "report.json").read_text())
    assert all("abstention_reason" in row for row in trace["rows"])


@pytest.mark.parametrize("use_calibration", [False, True])
def test_cli_keeps_calibration_and_final_reports_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_calibration: bool
) -> None:
    root = Path(__file__).parents[2]
    reference = root / "solution/reports/reference_evaluation.md"
    original = reference.read_bytes()
    monkeypatch.chdir(tmp_path)
    arguments = ["--hash-smoke", "evaluate"]
    if use_calibration:
        arguments.extend(["--cases", str(root / "data/evaluation/calibration.json")])
        report = tmp_path / "storage/calibration_evaluation.md"
        filename, count = "calibration.json", 6
    else:
        report = tmp_path / "storage/final_evaluation.md"
        filename, count = "questions.json", 16
    result = CliRunner().invoke(main, arguments)
    assert result.exit_code == 0, result.output
    assert f"Question set: `{filename}`" in report.read_text()
    assert len(json.loads(report.with_suffix(".json").read_text())["rows"]) == count
    assert reference.read_bytes() == original


@pytest.mark.parametrize("suffix", ["md", "json"])
def test_generated_results_cannot_replace_reference(suffix):
    reference = Path(__file__).parents[1] / "reports/reference_evaluation.md"
    original = reference.read_bytes()
    result = CliRunner().invoke(
        main,
        [
            "--hash-smoke",
            "evaluate",
            "--output",
            str(reference.with_suffix(f".{suffix}")),
        ],
    )
    assert result.exit_code == 2
    assert reference.read_bytes() == original


def test_cli_rejects_missing_question_file(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main, ["--hash-smoke", "evaluate", "--cases", str(tmp_path / "missing.json")]
    )
    assert result.exit_code != 0
    assert "does not exist" in result.output


@pytest.mark.parametrize(
    "provider_name,reasoning_effort",
    [
        ("groq", None),
        ("mistral", None),
        ("openrouter", None),
        ("openai", None),
        pytest.param("openai", "none", id="openai-none"),
    ],
)
@pytest.mark.parametrize("content", ["Evidence. [billing-refunds]"])
def test_provider_uses_the_configured_endpoint_and_bounded_requests(
    smoke_pipeline: RAGPipeline,
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    content: str | None,
    reasoning_effort: str | None,
) -> None:
    monkeypatch.delenv("OPENAI_REASONING_EFFORT", raising=False)
    if reasoning_effort:
        monkeypatch.setenv("OPENAI_REASONING_EFFORT", reasoning_effort)
    monkeypatch.setenv("LLM_PROVIDER", provider_name)
    monkeypatch.setenv(f"{provider_name.upper()}_API_KEY", "fake-review-key")
    for name in ("GROQ_MODEL", "MISTRAL_MODEL", "OPENROUTER_MODEL", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    provider = Settings.from_env().provider
    assert (
        provider.model
        == {
            "groq": "openai/gpt-oss-20b",
            "mistral": "ministral-14b-latest",
            "openrouter": "google/gemma-4-26b-a4b-it:free",
            "openai": "gpt-6-luna",
        }[provider_name]
    )
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.headers["authorization"] == "Bearer fake-review-key"
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "review-only",
                "object": "chat.completion",
                "created": 0,
                "system_fingerprint": None,
                "usage": None,
                "model": "fallback-model"
                if provider_name == "openrouter"
                else provider.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    with monkeypatch.context() as context:
        context.setattr(
            httpx.Client, "send", lambda self, request, **kwargs: respond(request)
        )
        generator = ProviderGenerator(provider)
        hits, _ = smoke_pipeline.retrieve("invoice refund")
        assert generator.generate("Refund?", hits) == (content or FALLBACK_TEXT)
        assert generator.mode == (
            "live openrouter/fallback-model"
            if provider_name == "openrouter"
            else f"live {provider_name}/{provider.model}"
        )
        assert requests[0].extensions["timeout"]["read"] == 30
        assert generator.client.model_dump()["max_retries"] == 0
        smoke_pipeline.generator = generator
        result = smoke_pipeline.answer(
            "What invoice number and payment references are needed for duplicate payments?"
        )
        assert result.status == ("answered" if content else "abstained")
        assert result.abstention_reason == (None if content else "generator_fallback")
    expected = provider.base_url
    assert str(requests[0].url) == expected + "/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == provider.model
    if provider_name == "openrouter":
        assert body["models"] == [body["model"], "openrouter/free"]
    else:
        assert "models" not in body
    token_key = "max_completion_tokens" if provider_name == "openai" else "max_tokens"
    assert body[token_key] == 1024
    if provider_name == "openai":
        assert body["reasoning_effort"] == (reasoning_effort or "low")
    if provider_name == "openai" and reasoning_effort is None:
        assert "temperature" not in body
    elif provider_name == "groq":
        assert body["temperature"] == pytest.approx(0, abs=1e-7)
    else:
        assert body["temperature"] == 0
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    assert "different service or request type" in body["messages"][0]["content"]


def test_cli_configuration_errors_are_actionable() -> None:
    result = CliRunner().invoke(main, ["--hash-smoke", "--min-score", "nan", "index"])
    assert result.exit_code != 0
    assert "MIN_SCORE" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    "reason,content",
    [
        ("length", "Partial [billing-refunds]"),
        ("content_filter", "Blocked"),
        ("stop", None),
        ("stop", ""),
        ("stop", "  "),
        (None, "Partial"),
    ],
)
def test_provider_rejects_unusable_replies(monkeypatch, reason, content):
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-only")
    provider = Settings.from_env().provider
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "system_fingerprint": None,
                "usage": None,
                "model": provider.model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": reason,
                        "message": {"role": "assistant", "content": content},
                    }
                ],
            },
        )

    with monkeypatch.context() as context:
        context.setattr(
            httpx.Client, "send", lambda self, request, **kwargs: respond(request)
        )
        with pytest.raises(ValueError):
            ProviderGenerator(provider).generate("Test", [])
    assert len(requests) == 1


def test_provider_rejects_empty_choices(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-only")
    provider = Settings.from_env().provider
    monkeypatch.setattr(
        httpx.Client,
        "send",
        lambda self, request, **kwargs: httpx.Response(
            200, request=request, json={"choices": []}
        ),
    )
    with pytest.raises(ValueError, match="no choices"):
        ProviderGenerator(provider).generate("Test", [])


@pytest.mark.parametrize(
    "command", [["ask", "What is the duplicate payment policy?"], ["evaluate"]]
)
@pytest.mark.parametrize("rate_limited", [False, True, "google"])
def test_cli_generation_errors_are_actionable(
    smoke_pipeline, monkeypatch, tmp_path, command, rate_limited
):
    error = (
        LangChainException("private provider body")
        if rate_limited == "google"
        else (
            RateLimitError(
                "private provider body",
                response=httpx.Response(
                    429, request=httpx.Request("POST", "https://example.invalid")
                ),
                body=None,
            )
            if rate_limited
            else ValueError("Incomplete provider response: length.")
        )
    )

    def fail(*args):
        raise error

    monkeypatch.setattr(smoke_pipeline.generator, "generate", fail)
    monkeypatch.setattr(
        "solution.rag_project.cli.build_pipeline", lambda *args: smoke_pipeline
    )
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(main, ["--hash-smoke", *command])
    assert result.exit_code != 0
    assert (
        ("LangChainException" if rate_limited == "google" else "RateLimitError")
        in result.output
        if rate_limited
        else "Incomplete" in result.output
    )
    assert "private provider body" not in result.output
    assert "Traceback" not in result.output
