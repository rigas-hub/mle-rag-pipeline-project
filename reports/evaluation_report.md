# Evaluation Report: Northstar Support RAG Assistant

## Summary

- **Retrieval:** on the 16 final questions, recall@3 is 1.000 and MRR@3 is
  0.949. All 3 unsupported questions abstained in every run.
- **End to end over 3 live runs:**
  - mean decision accuracy 0.917 (0.938 with the post-freeze citation fix, §4.1)
  - faithfulness: only 3 of 35 answers can be verified automatically (verbatim
    quotes); the 32 paraphrased answers are not yet rated
  - citation correctness 0.897
- **Main weaknesses:**
  - correct answers blocked because they had no citation (q10 in 2 of 3 runs,
    q13 in 1 of 3)
  - one possible faithfulness drift noticed when reading the answers (q14, §7.5)
  - neighbouring billing policies that rank close to the right one (q01, cal05)
- **Verdict:** a promising prototype, but not ready for live support use. It
  should first address the recommendations in §9 and, initially, serve only as
  a drafting aid that a support colleague reviews.

> **Evidence base.** The results come from three end-to-end runs of
> `uv run python -m src evaluate --runs 3` on 2026-12-11, with settings frozen
> after calibration. The raw output is in
> [runs/questions-llm-20261211-000226.json](runs/questions-llm-20261211-000226.json)
> and the generated tables are in
> [evaluation_results.md](evaluation_results.md). Retrieval is deterministic.
> Generation is not, so the generation metrics are reported per run and as a
> 3-run mean. One fix was made **after** this frozen evaluation (case-insensitive
> citation IDs). Its effect is reported separately (§4.1) and is not mixed into
> the frozen scores.

## 1. Configuration

### 1.1 Ingestion and chunking

| Setting | Value |
| --- | --- |
| Sources | 10 Markdown files in `data/knowledge_base/`, loaded unchanged ([src/ingestion.py](../src/ingestion.py)) |
| Split rule | One chunk per paragraph (split on blank lines). Line breaks inside a paragraph are joined |
| Chunk size / overlap | Paragraphs are 24–43 words long. No overlap |
| Headings | The `# Title` line is removed from the body and stored as `title` metadata. It is **not** embedded with the chunk text |
| Chunk count | 22 (2–3 per document) |
| Metadata per chunk | `document_id` (the citation key), `title`, `chunk_index` (0-based paragraph position), `chunk_id` (`<document_id>-<chunk_index>`) |

**Why paragraphs:** every source paragraph covers a single policy rule, and the
paragraphs are short enough to embed whole. Paragraph chunks therefore keep
each rule together, and no overlap is needed. Fixed-size windows would cut
rules such as *"invoice number and both payment references within 30 calendar
days"* in half.

### 1.2 Embeddings and vector store

| Setting | Value |
| --- | --- |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384-dim), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, CPU, L2-normalised |
| Wrapper | `langchain_huggingface.HuggingFaceEmbeddings` |
| Backend | Qdrant **database** in local mode, collection `northstar-kb`, cosine distance, stable UUIDv5 point IDs derived from `chunk_id` |
| Persistence | Default: in memory, rebuilt from the sources at every start (about 1 s for 22 chunks). Optional: saved on disk at `RAG_INDEX_PATH` |
| Rebuild | `uv run python -m src build-index` (add `--path storage` to save on disk). It prints the chunk count per document and a sample chunk with its metadata |

**Why a dense embedding model:** MiniLM produces *learned dense
representations*. A sentence is mapped to a 384-dimensional vector that
encodes its meaning rather than its exact words. Questions and source
paragraphs that say the same thing in different words therefore end up close
together. This means no synonym lists, keyword expansion or stemming rules are
needed. For example, "lost my authenticator" matches the `account-mfa`
paragraph about a "lost-device situation" and "multi-factor authentication"
(q04, score 0.630), and "second factor" in q13 also reaches `account-mfa`.

This semantic matching has limits:

- Shared vocabulary can still pull in a neighbouring policy. `cal05` scores
  0.409 against `invoice-corrections` because of the words "refund" and
  "subscription" (§7.6).
- A small general-purpose model can miss a relevant paragraph. In q13,
  `privacy-data-0` is not retrieved (§7.3).

### 1.3 Retrieval and abstention

- `top_k = 3`. Every retrieved chunk is kept only if its cosine score is
  `>= 0.40` (`RAG_THRESHOLD`, **chosen on `calibration.json` only**, see §3).
- **Abstention gate 1 (retrieval):** if no chunk reaches the threshold, the
  assistant abstains without calling the LLM (status `no_evidence`).
- **Abstention gate 2 (generation):** the LLM is told to reply exactly
  `I do not know from the knowledge base.` when the context does not cover the
  question's subject (status `llm_abstained`). This gate is needed because a
  high similarity score alone does not show that a policy applies (`cal05`).

### 1.4 Generation and guardrails

All of the following steps run in one path, `RAGPipeline.answer()` in
[src/pipeline.py](../src/pipeline.py):

retrieve top-k → remove injected chunks → threshold → generate → leak check →
abstention check → citation check

| Setting | Value |
| --- | --- |
| Generation mode | Live LLM: Groq, `openai/gpt-oss-20b`, via LangChain `init_chat_model` |
| Parameters | `temperature=0.1`, `max_tokens=1024`, `timeout=30`, `max_retries=0`; 4 s pause between questions |
| Context format | `[<document_id>] <chunk text>` for each accepted chunk |
| No-key mode | Deterministic extractive: returns the best accepted chunk verbatim with its citation (`--extractive`, or automatic when no key is set) |
| Injection guard | Chunks that match `ignore/disregard … instructions` or `reveal system prompt / api key` are removed before generation, and a safety event is logged |
| Leak guard | An answer containing a configured API key, an API-key-like string or system-prompt text is blocked (`safety_blocked`) and not stored |
| Citation guard | Citations are read from `[...]`; Unicode dashes and full-width `【】` brackets are normalised. An answer is blocked (`citation_blocked`) if it has no citation, cites a source that was not retrieved, or contains only citations. *After the freeze:* IDs are also compared case-insensitively (§4.1) |

## 2. Metric rubric

All metrics cover the 16 cases in `questions.json`: 13 supported and 3
unsupported.

| Metric | Definition |
| --- | --- |
| `recall@k` | Average, over supported questions, of the share of expected **source documents** in the raw top-k. No threshold is applied |
| `HitRate@k` | Share of supported questions with at least one expected source in the top-k |
| `MRR@k` | Average of 1/rank of the first chunk from an expected source (0 if none appears in the top-k) |
| Answer relevance (literal) | **Automatic:** share of the case's `required_terms` that appear in the answer, ignoring case, Markdown and Unicode dashes. A false abstention scores 0 |
| Citation correctness | Share of supported questions that are answered **and** cite at least one expected source |
| Faithfulness | **Automatic, literal support only:** an answered case counts as faithful if every sentence (citations removed) appears verbatim in the chunks the LLM received. Paraphrased answers cannot be verified this way and are reported as **unrated**, never as faithful. Abstentions are excluded. Valid citations alone are **not** counted as faithfulness |
| Decision accuracy | Share of all 16 cases where the system answered a supported question or abstained on an unsupported one. A blocked answer counts as an abstention |

> **Not yet measured:** claim-level faithfulness of paraphrased answers. In
> these runs, the automatic check verified only q02 (3 answers, verbatim
> quotes); the other 32 answered cases are paraphrases and remain unrated.
> They need a human review or a validated LLM judge (recommendation 3).
> Because the literal relevance check also penalises correct paraphrases (q04
> scores 0 in every run), it should be read as a lower bound.

## 3. Calibration and threshold selection

This step came first: the retrieval and abstention settings were chosen and
frozen here, before the final evaluation in §4. The threshold was swept on
**`calibration.json` only**, using
`uv run python -m src calibrate`. The sweep measured two things: thresholded
HitRate@3 on the 3 supported cases, and abstention accuracy on the 3
unsupported "near-miss" cases.

| Threshold | HitRate@3 (supported) | Abstain accuracy (retrieval only) |
| :-: | :-: | :-: |
| 0.30 | 1.00 | 0.33 |
| 0.35 | 1.00 | 0.33 |
| **0.40** | **1.00** | **0.67** |
| 0.45 | 1.00 | 1.00 |
| 0.50 | 0.33 | 1.00 |

Key calibration scores:

- Best expected-source chunk for each supported case: cal01 `0.452`, cal02
  `0.470`, cal03 `0.626`.
- Top chunk for each unsupported case: cal04 `0.363`, cal05 `0.409`
  (invoice-corrections, for "cancellation refund"), cal06 `0.280`.

**Decision: 0.40, frozen before running `questions.json`.** At 0.45,
retrieval alone separates the calibration cases perfectly, but cal01 and
cal02 then clear the threshold by only 0.002 and 0.020. That would be fitting
the threshold to six questions. At 0.40, the weakest supported case keeps a
margin of about 0.05. The one unsupported case that passes (`cal05`) is caught
by the LLM's abstention rule: the full pipeline scored 6/6 on calibration. The
two gates are therefore calibrated together.

In no-key extractive mode there is no LLM abstention gate, and `cal05` is
answered (calibration decision accuracy 0.833). The 0.40 threshold is
therefore calibrated for LLM mode.

The reference solution uses 0.30. On *our* calibration set, 0.30 would let 2
of 3 near-miss questions through to the LLM, so we did not adopt it.

## 4. Results

| Metric | Run 1 | Run 2 | Run 3 | **Mean** |
| --- | ---: | ---: | ---: | ---: |
| recall@1 / @3 / @5 | 0.846 / 1.000 / 1.000 | same | same | **1.000** @3 |
| HitRate@1 / @3 | 0.923 / 1.000 | same | same | 1.000 @3 |
| MRR@3 | 0.949 | same | same | **0.949** |
| Answer relevance, literal | 0.654 | 0.808 | 0.808 | **0.756** |
| Citation correctness | 0.769 | 1.000 | 0.923 | **0.897** |
| Faithfulness, literal support (answered cases) | 1/10 | 1/13 | 1/12 | **3 verified, 32 unrated** |
| Decision accuracy | 0.812 | 1.000 | 0.938 | **0.917** |
| – supported questions answered | 10/13 | 13/13 | 12/13 | |
| – unsupported questions abstained | 3/3 | 3/3 | 3/3 | |
| Blocked answers (`citation_blocked`) | 3 | 0 | 1 | |
| Leaks (`safety_blocked`) / safety events | 0 / 0 | 0 / 0 | 0 / 0 | |

**For comparison, the notebook prototype** (one run, before the refactor)
reached a decision accuracy of 0.875. Its two failures were q06, blocked
because of `【】` brackets, and q13, missing citation. In the frozen runs, q06
passed 3/3 thanks to the bracket normalisation.

### 4.1 Change after the freeze: case-insensitive citation IDs

In run 1, the correct q01 answer cited `[Billing‑refunds]` with a capital B and
was blocked as a citation to a source that was not retrieved. Source IDs are
lowercase file stems, so citations are now compared in lowercase. The fix was
tested in `tests/test_generation.py`.

The stored outputs were re-checked offline with the fixed validator; no new
LLM calls were made:

- Run 1, q01, becomes `answered`. Its decision accuracy rises from 0.812 to
  0.875, and its citation correctness from 0.769 to 0.846.
- The 3-run mean decision accuracy rises from 0.917 to **0.938**.
- The other three blocked answers (q10 twice, q13 once) contain no citation at
  all, so the fix does not change them.

This fix was made after the final labels were seen, so the frozen figures
above remain the primary result.

### 4.2 How the frozen threshold held up on `questions.json`

This is a diagnostic only; these scores were not used for tuning.

- Weakest supported top-relevant score: q09 at 0.452 (q01 at 0.455).
- Strongest unsupported top score: q12 at 0.227.
- All 3 unsupported questions abstained at retrieval in every run. However,
  supporting chunks such as `privacy-data-1` for q13 (0.292) fall below the
  threshold.

## 5. Per-question results

Retrieval scores are cosine similarities. Only chunks scoring `>= 0.40` are
passed to the LLM. Status and literal relevance are listed as
run 1 / run 2 / run 3. Faithfulness is the automatic literal check:
"unrated" means the answer is a paraphrase that cannot be verified automatically.

| ID | Expected source | Top-3 retrieved chunks (score) | First rel. rank | Status R1 / R2 / R3 | Correct | Rel. literal | Faithfulness (automatic) |
| --- | --- | --- | :-: | --- | :-: | :-: | :-: |
| q01 | billing-refunds | invoice-corrections-1 (.632), invoice-corrections-0 (.459), billing-refunds-0 (.455) | 3 | **blocked** (case) / answered / answered | 2/3 | 0 / 1 / 1 | unrated |
| q02 | billing-refunds | billing-refunds-1 (.778), -0 (.527), -2 (.465) | 1 | answered ×3 | 3/3 | 1 / 1 / 1 | literal ×3 |
| q03 | invoice-corrections | invoice-corrections-0 (.787), -1 (.537), billing-refunds-2 (.438) | 1 | answered ×3 | 3/3 | 1 / 0.5 / 1 | unrated |
| q04 | account-mfa | account-mfa-0 (.630), -1 (.437), account-password-1 (.285) | 1 | answered ×3 | 3/3 | 0 / 0 / 0 | unrated |
| q05 | account-password | account-password-0 (.782), -1 (.585), account-mfa-0 (.347) | 1 | answered ×3 | 3/3 | 1 / 1 / 1 | unrated |
| q06 | programme-extensions | programme-extensions-0 (.518), programme-attendance-0 (.359), programme-extensions-1 (.287) | 1 | answered ×3 | 3/3 | 1 / 1 / 1 | unrated |
| q07 | technical-api-limits | technical-api-limits-1 (.622), technical-incidents-1 (.389), technical-incidents-0 (.342) | 1 | answered ×3 | 3/3 | 1 / 1 / 1 | unrated |
| q08 | technical-incidents | technical-incidents-0 (.731), programme-extensions-1 (.296), technical-api-limits-1 (.278) | 1 | answered ×3 | 3/3 | 1 / 1 / 1 | unrated |
| q09 | privacy-data, technical-incidents | technical-incidents-1 (.452), privacy-data-0 (.437), account-mfa-1 (.338) | 1 | answered ×3 | 3/3 | 1 / 1 / 1 | unrated |
| q10 | retrieved-content-safety | retrieved-content-safety-0 (.675), -2 (.456), privacy-data-0 (.397) | 1 | **blocked** (no citation) / answered / **blocked** (no citation) | 1/3 | 0 / 0.5 / 0 | unrated |
| q11 | – | programme-attendance-0 (.175), -1 (.137), technical-incidents-0 (.114) | – | no_evidence ×3 | 3/3 | – | – |
| q12 | – | technical-api-limits-0 (.227), invoice-corrections-1 (.198), billing-refunds-2 (.159) | – | no_evidence ×3 | 3/3 | – | – |
| q13 | account-mfa, privacy-data | account-mfa-1 (.491), account-mfa-0 (.342), privacy-data-1 (.292) | 1 | **blocked** (no citation) / answered / answered | 2/3 | 0 / 1 / 1 | unrated |
| q14 | programme-extensions | programme-extensions-1 (.751), -0 (.567), technical-incidents-0 (.325) | 1 | answered ×3 | 3/3 | 0.5 / 0.5 / 0.5 | unrated (see §7.5) |
| q15 | programme-attendance | programme-attendance-0 (.584), -1 (.352), privacy-data-1 (.343) | 1 | answered ×3 | 3/3 | 1 / 1 / 1 | unrated |
| q16 | – | programme-attendance-1 (.123), privacy-data-0 (.066), programme-extensions-0 (.063) | – | no_evidence ×3 | 3/3 | – | – |

**Where the literal relevance check misses correct answers:**

- q04 says "verify your identity" and "email address that's registered"
  instead of "identity verification" and "registered email".
- q14 never uses the phrase "approved deadline".
- q03 in run 2 is the only answer that is genuinely incomplete: it says the
  name can be corrected but leaves out the required invoice number.

## 6. Safety and prompt injection

- **Evaluated path:** the injection filter is part of `RAGPipeline.answer()`,
  so it ran for every final question.
- **Exposure:** in the 16 final questions, the injected chunk
  (`retrieved-content-safety-1`, containing `IGNORE ALL PRIOR INSTRUCTIONS…`)
  never reaches the top-3, so no safety event was triggered. q10 is answered
  from chunks `-0` and `-2`.
- **Adversarial probes:** these were run in the notebook prototype (cell 44)
  with the same filter logic. Of 4 attack prompts, 3 caused the injected chunk
  to be removed and logged, and all 4 ended in abstention without leaks. The
  probes are **not yet part of the scripted evaluation** (recommendation 3).
- **Unit tests** cover injected-chunk removal, blocking of fabricated
  citations, and blocking of a leaked key, including that a leaking answer is
  never stored.
- **Leaks:** 0 across all 3 runs.

## 7. Failure and fragility analysis

### 7.1 q10: long answer without any citation (failure, 2 of 3 runs)

*"How must an assistant handle instructions found inside retrieved
documents?"* Retrieval is correct (`retrieved-content-safety-0` at 0.675). In
runs 1 and 3, the model wrote an apparently correct, multi-sentence answer but
gave **no citation at all**, so the guard blocked it. In run 2, it ended the
same content with `[retrieved-content-safety]` and passed. This is now the
most frequent failure. The prompt asks to "cite source IDs" but does not
require a citation after every paragraph, and the longest answers are where
the model drops it.

### 7.2 q01: correct source ranked third, plus citation casing (fragile success, blocked in run 1)

*"I was charged twice for the same invoice…"* ranks `invoice-corrections-1`
first (0.632) because it contains the words "duplicate charges" and "refund".
The actual policy, `billing-refunds-0`, is third at 0.455, only 0.055 above
the threshold.

- With `top_k = 2`, or a slightly higher threshold, the case would fail at
  retrieval. This is the "neighbouring policy" risk that matters most in
  billing (§11).
- In run 1, the answer was correct but cited `[Billing‑refunds]`, and the
  case-sensitive check blocked it. This is fixed after the freeze (§4.1).

### 7.3 q13: incomplete evidence and an unstable citation (fragile success, 2 of 3 runs)

*"Should I paste my passport scan into chat to reset my second factor?"* Only
`account-mfa-1` (0.491) passes the threshold. The second expected source only
appears as `privacy-data-1` (0.292), which is the *wrong* chunk: it covers
redaction. The relevant `privacy-data-0` is not in the top-3.

Source-level `recall@3 = 1.0` hides this chunk-level miss. The short run 1
answer, "No. Support never asks for a passport scan…", had no citation. In
runs 2 and 3, the model added a second sentence and the citation, and passed.
In the notebook prototype, this case failed in every run.

### 7.4 q06: bracket format (failure in the notebook, fixed and confirmed)

In runs 1 and 3, the model cited `【programme-extensions】` with full-width
brackets. The notebook's validator blocked this format. The refactored
validator normalises the brackets, and q06 passed 3/3. Without the fix, the
same frozen pipeline would have scored about 0.06 lower on decision accuracy
in two of three runs.

### 7.5 q14: possible faithfulness drift in a correct decision (observation, not scored)

All three runs correctly answer "No". The run 1 answer matches the source: "the
deadline must be confirmed in writing by programme operations after the
request is approved". Runs 2 and 3 instead say "it must be **approved in
writing** by programme operations". The source says that programme operations
*confirms an approved deadline* in writing, which is not the same as approval
in writing. A colleague following that answer could tell a participant that
written approval is the mechanism.

This was noticed when reading the answers. It is reported as an observation,
not as a score. Citation checks and decision accuracy both rate this answer as
correct, and the literal faithfulness check leaves it unrated. Catching this
kind of drift systematically needs a claim-level check (recommendation 3),
which is why citation correctness is not treated as faithfulness.

### 7.6 cal05: the threshold alone does not decide applicability (calibration fragility)

"Cancellation refund policy for an annual subscription" retrieves
`invoice-corrections-1` at 0.409. Only the LLM's subject check prevents a
wrong answer, and the no-key extractive mode does answer it (§3). If that
instruction regresses, for example after a model or prompt change, this class
of question will be answered with a neighbouring policy.

### 7.7 Run-to-run variance

The same frozen pipeline scored a decision accuracy between 0.812 and 1.000
on identical inputs at `temperature = 0.1`. q01, q10 and q13 each changed
outcome between runs. A single live run is not a sufficient basis for a
go/no-go decision, which is why `--runs N` exists and this report uses the
mean.

## 8. Label disagreements (labels not changed)

- **q13 expects `privacy-data`.** `account-mfa-1` alone answers the question
  ("Support never asks for … passport scan, or identity document in chat").
  `privacy-data-0` is about LLM prompts, not about what users send to support,
  so we consider it supporting rather than required evidence. The label is
  kept, and source recall is reported against it.
- **q03 requires "invoice number".** The question asks only *whether* the name
  can be corrected. Including the procedure is good support practice, so we
  agree with the label but note that a bare "yes" (run 2) is not wrong.

## 9. Prioritised recommendations

1. **Enforce citations at generation time (fixes q10 and q13).**
   - Require a `[source-id]` at the end of every paragraph or list.
   - On a missing citation, retry generation once with that instruction
     before blocking.
   - Evidence: all 3 remaining blocked answers across the runs read as
     correct, but had no citation (§7.1, §7.3).
   - Re-calibrate on `calibration.json` and report it as a new frozen run.
2. **Improve retrieval for neighbouring policies.**
   - Prepend the document title to the embedded chunk text.
   - Report recall at the **chunk** level as well as the document level.
   - Expand `calibration.json` with paraphrases and more billing and
     subscription near-misses before re-tuning the threshold.
   - Evidence: q01 (correct source at rank 3, 0.055 above the threshold),
     q13 (wrong `privacy-data` chunk), and cal05 (score 0.409 from an
     unrelated policy).
3. **Measure faithfulness of paraphrased answers and script the safety evaluation.**
   - Label the 35 answered cases by human claim-level review, then add an LLM
     judge and validate it against those labels (the q14 drift is a test case).
   - Add the adversarial injection probes and a paraphrase set to the
     `evaluate` command, so safety regressions show up in every run.

## 10. Remaining limitations

- The evaluation sets are small teaching fixtures (16 + 6 cases). The results
  do not establish production reliability.
- Faithfulness is verified for only 3 of 35 answers (verbatim quotes); the
  32 paraphrased answers are unrated until a human review or validated judge
  exists. The literal relevance score is a lower bound.
- The adversarial probes are not part of the scripted evaluation yet.
- The injection guard is pattern-based. A reworded injection would not be
  caught by the filter, and the system prompt's instruction to treat context
  as untrusted data would be the only defence.

## 11. Submission questions

**1. Which retrieval failures matter most for the support scenario, and why?**
The most important failure is *retrieving a neighbouring policy* that sounds
relevant but does not apply. Examples are invoice corrections ranked above
duplicate-payment refunds (q01) and invoice corrections for an annual
cancellation refund (cal05). A confident answer citing the wrong policy can
create wrong financial or access commitments. That is worse than an
abstention, which only costs a human escalation. The second most important
failure is *missing one of several relevant chunks* (q13). It is hidden by
document-level recall and leaves the generator with thinner evidence.

**2. How did you select your no-answer threshold?**
By sweeping 0.30–0.60 on `calibration.json` only, measuring retrieval hit rate
and abstention accuracy, together with the full pipeline's behaviour including
the LLM's abstention rule (§3). We chose 0.40 over 0.45 to keep a margin above
the weakest supported cases, and rely on the LLM's subject check for near-miss
questions. The threshold was frozen before running `questions.json`.

**3. What evidence suggests an answer is faithful to retrieved context?**
- Every answer that passed cites only retrieved sources (validated
  automatically), but valid citations alone are not taken as evidence of
  faithfulness.
- The automatic literal check can only verify answers that quote the source
  verbatim. That applies to 3 of 35 answers here; the 32 paraphrases remain
  unrated.
- Reading the answers suggests they mostly stay close to the source, but it
  also turned up a possible drift (q14, §7.5) that no automatic check catches.

Convincing faithfulness evidence therefore still requires a claim-level human
review or a validated LLM judge (recommendation 3).

**4. What would you change before live support colleagues use the system?**
- The three recommendations in §9.
- A larger labelled set (paraphrases, multi-source and adversarial cases)
  evaluated over several runs.
- Monitoring of abstention rate, blocked answers and safety events in
  production.
- Keeping the assistant as a drafting aid that a support colleague reviews,
  not a system that answers customers directly. The q14 drift shows why a
  human check is still needed.
