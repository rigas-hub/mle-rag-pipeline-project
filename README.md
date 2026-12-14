# Northstar Support RAG Assistant

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-0.13.5+-DE5FE9?logo=uv&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-FFD21E?logo=huggingface&logoColor=black)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?logoColor=white)
![Groq](https://img.shields.io/badge/Groq-F55036?logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)

A local-first retrieval-augmented generation (RAG) assistant for the support team of Northstar, a fictional platform for professional learning programmes. It answers questions about billing, account access, programme policies, technical incidents and privacy **only from approved knowledge-base articles**. Every answer cites its sources, and the assistant abstains when the evidence is missing or does not apply. Instructions found inside retrieved documents are treated as untrusted data.

The assignment is described in [project-description.md](project-description.md). The design decisions, results and failure analysis are in the [evaluation report](reports/evaluation_report.md).

## What This Project Demonstrates

- Paragraph-level chunking that keeps `document_id`, `title` and `chunk_index` with each chunk for citation.
- Dense retrieval with pinned `all-MiniLM-L6-v2` embeddings in a local Qdrant collection, rebuilt from the sources with one command.
- Two abstention gates: a cosine-score threshold (0.40) selected on the calibration set only and frozen before the final run, and an LLM subject check for questions that are close to a policy but not covered by it.
- Grounded generation with Groq (`openai/gpt-oss-20b`). A deterministic extractive mode runs without an API key.
- Guardrails in a single `RAGPipeline.answer()` path: injected-instruction filtering, leak detection, and rejection of missing or fabricated citations.
- Evaluation over repeated live runs: recall@k, MRR, literal answer relevance, citation correctness, literal faithfulness and decision accuracy.

## How It Works

```mermaid
flowchart TD
    A["Knowledge base<br>10 Markdown articles"] --> B["Paragraph chunks<br>+ metadata"]
    B --> C["MiniLM embeddings<br>Qdrant collection"]
    Q["Support question"] --> R["Top-3 retrieval"]
    C --> R
    R --> S["Remove injected<br>instructions"]
    S --> T{"Score ≥ 0.40?"}
    T -->|No| N["Abstain<br>no_evidence"]
    T -->|Yes| G["Generate answer<br>from context only"]
    G --> L{"Leak, abstention<br>and citation checks"}
    L -->|Pass| A2["Cited answer"]
    L -->|Fail| N2["Blocked or<br>abstained"]
```

| Module | Responsibility |
| --- | --- |
| [src/ingestion.py](src/ingestion.py) | Loading sources, paragraph chunking, embeddings, Qdrant index |
| [src/retrieval.py](src/retrieval.py) | Top-k search with scores and evidence threshold |
| [src/safety.py](src/safety.py) | Filtering of injected instructions, output leak detection |
| [src/generation.py](src/generation.py) | Prompt, LLM providers, extractive baseline, citation validation |
| [src/pipeline.py](src/pipeline.py) | The end-to-end `RAGPipeline.answer()` path |
| [src/evaluation.py](src/evaluation.py) | Metrics, threshold sweep, JSON and Markdown outputs |
| [src/cli.py](src/cli.py) | Command-line interface |

The design was first prototyped in [experimentation.ipynb](experimentation.ipynb) and then refactored into `src/`.

## Results at a Glance

Final evaluation on the 16 cases in `questions.json` (13 supported, 3 unsupported), three live runs with frozen settings:

| Metric | Result |
| --- | --- |
| recall@3 / MRR@3 | 1.000 / 0.949 |
| Decision accuracy (3-run mean) | 0.917 (0.938 with the post-freeze citation fix) |
| Citation correctness (3-run mean) | 0.897 |
| Unsupported questions abstained | 3/3 in every run |
| Leaks / safety-blocked answers | 0 |
| Faithfulness (literal check) | 3 answers verified, 32 paraphrases not yet rated |

**Verdict:** a promising prototype, but not ready for live support use. The main weaknesses are correct answers blocked because they lack a citation, neighbouring billing policies that rank close to the correct one, and paraphrase faithfulness that has not been verified yet. Until these are addressed, the assistant should only draft answers for a support colleague to review. See the [evaluation report](reports/evaluation_report.md) for per-question results, failure analysis, recommendations and the answers to the submission questions (§11).

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5+ and Python 3.13.17+ (see [.python-version](.python-version)). Run all commands from the repository root; the command examples use Bash (on Windows, use Git Bash or WSL).

```bash
git clone <copied-ssh-url>
cd <repo-name>
uv sync
cp .env.example .env
```

For live generation, set `GROQ_API_KEY` in `.env`. Without a key, the pipeline automatically uses the deterministic extractive mode. Other providers (Mistral, OpenRouter, Google AI Studio, OpenAI) and the retrieval settings (`RAG_TOP_K`, `RAG_THRESHOLD`, `RAG_GENERATION`, `RAG_INDEX_PATH`) are documented in [.env.example](.env.example). Never commit `.env`.

The first run downloads the MiniLM model (pinned revision, CPU). Qdrant runs in local mode and needs neither Docker nor an account.

## Usage

```bash
uv run python -m src build-index                 # rebuild the index, print chunk summary and a sample chunk
uv run python -m src build-index --path storage  # persist the index on disk (then set RAG_INDEX_PATH=storage)
uv run python -m src ask "How quickly does a password reset link expire?"
uv run python -m src calibrate                   # threshold sweep + full pipeline on calibration.json
uv run python -m src evaluate --runs 3           # questions.json -> reports/runs/*.json + reports/evaluation_results.md
```

Add `--extractive` to `ask`, `calibrate` or `evaluate` to force the no-key mode.

Run the tests:

```bash
uv run pytest tests                       # unit and integration tests
uv run pytest tests -m "not integration"  # offline unit tests only (no model download)
```

## Repository Layout

```text
.
├── data/
│   ├── knowledge_base/        Approved support articles (unchanged)
│   └── evaluation/            calibration.json and questions.json
├── reports/
│   ├── evaluation_report.md   Design decisions, results, failure analysis
│   ├── evaluation_results.md  Generated metric tables
│   ├── runs/                  Raw JSON output of evaluation runs
│   └── presentations/         Project presentations
├── src/                       RAG pipeline (see module table above)
├── tests/                     Unit and integration tests
├── solution/                  Reference implementation supplied with the assignment
├── experimentation.ipynb      Notebook prototype
├── project-description.md     Assignment
├── .env.example
├── pyproject.toml
└── uv.lock
```

## Next Steps

The prioritised recommendations from the [evaluation report (§9)](reports/evaluation_report.md#9-prioritised-recommendations):

1. Enforce a citation after every paragraph and retry once before blocking an answer.
2. Improve retrieval for neighbouring policies: embed titles with the chunk text, report chunk-level recall, and expand the calibration set.
3. Measure the faithfulness of paraphrased answers with a human-validated judge, and add adversarial injection probes to the scripted evaluation.

## References

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) - Lewis et al., 2020
- [Sentence-BERT](https://arxiv.org/abs/1908.10084) - Reimers and Gurevych, 2019
- [OWASP LLM Prompt Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- [Qdrant Local Quickstart](https://qdrant.tech/documentation/quickstart/)
