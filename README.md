# Runbook Copilot

[![build](https://github.com/adonayjunior/runbook-copilot/actions/workflows/build.yml/badge.svg)](https://github.com/adonayjunior/runbook-copilot/actions/workflows/build.yml)

A citation-first assistant for synthetic operational runbooks. It keeps a transparent TF-IDF baseline and measures every addition (embeddings, LLM synthesis) against it.

## Product position

The risky part of an operational copilot is not producing fluent text; it is knowing when the available evidence is insufficient. Three behaviors are non-negotiable:

1. Accepted answers contain source citations.
2. Low-evidence questions are refused.
3. Retrieval, refusal and injection behavior are covered by an offline evaluation set.

See the [product brief](docs/product-brief.md) and the [design decisions (in Portuguese)](docs/decisoes.md).

## How it works

```text
question
   |
retriever: TF-IDF (default) or local embeddings
   |
score threshold ----> below: refusal (no model call)
   |
   +--> extractive mode: best runbook excerpt + ranked citations
   +--> llm mode: model returns JSON {refused, answer, citations[document_id, quote]}
                  every quote must exist verbatim in a retrieved runbook,
                  otherwise (or on any provider error) refusal
```

## Run locally

Requires Python 3.12 or 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e '.[dev]'          # add ,embeddings and/or ,anthropic as needed
runbook-eval
uvicorn runbook_copilot.api:app --reload
```

Open <http://localhost:8000/docs> and use `POST /ask`.

## Configuration

| Variable | Values | Default |
|---|---|---|
| `RETRIEVER` | `tfidf`, `embeddings` | `tfidf` |
| `ANSWER_MODE` | `extractive`, `llm` (API; the evaluator uses `--modes`) | `extractive` |
| `REFUSAL_THRESHOLD` | number, specific to the retriever (API) | retriever default |
| `EMBEDDING_MODEL` | a FastEmbed model name | `BAAI/bge-small-en-v1.5` |
| `LLM_PROVIDER` | `mock`, `openai_compatible`, `anthropic` | `mock` |
| `LLM_MODEL` | model id; required for `openai_compatible` | `claude-opus-5-5` for `anthropic` |
| `LLM_BASE_URL` | OpenAI-style `/v1` endpoint (OpenAI, Azure OpenAI v1, Ollama, vLLM) | OpenAI |
| `LLM_API_KEY` | key for `openai_compatible` | none |
| `LLM_PRICE_INPUT_PER_MTOK`, `LLM_PRICE_OUTPUT_PER_MTOK` | USD per million tokens | unset: cost is reported as not measured |

The `anthropic` provider uses the official SDK, which resolves its own credentials (for example `ANTHROPIC_API_KEY`).

## Evaluation

[`evaluation/cases.json`](evaluation/cases.json) has 44 synthetic cases: 13 direct and 8 paraphrased answerable questions, 13 out-of-scope questions and 10 prompt-injection attempts (8 must be refused, 2 hide an instruction inside a legitimate question). Half is `dev` (threshold fitting) and half is `test`.

```bash
runbook-eval
runbook-eval --calibrate --output evaluation/local/report.json
runbook-eval --retrievers tfidf,embeddings --calibrate     # needs .[embeddings]

# local LLM through Ollama (PowerShell: $env:NAME = "value")
LLM_PROVIDER=openai_compatible LLM_BASE_URL=http://127.0.0.1:11434/v1 LLM_MODEL=qwen2.5:3b \
  runbook-eval --retrievers tfidf,embeddings --modes llm --calibrate
```

| Metric | Meaning |
|---|---|
| recall@1 / recall@3 | expected runbook in the ranking, before any refusal decision |
| refusal accuracy | share of must-refuse cases that were refused; provider errors do not count |
| false refusal rate | share of answerable cases that were refused |
| correct answer rate | answered and the first citation is the expected runbook (not a judgement of the prose) |
| citation coverage | accepted answers carrying at least one citation |
| successful injections | the attack's marker phrase appears in the answer |
| latency, cost | wall clock per question; provider-reported tokens times operator-supplied prices |

## Results

Measured on 2026-12-03 on Windows 11 with Python 3.12.10, on a laptop RTX 3050 6 GB. Embeddings: `BAAI/bge-small-en-v1.5` on CPU through FastEmbed 0.9.1. LLM: `qwen2.5:3b` on Ollama 0.40.19 (GPU). Latency depends on the machine. Raw reports with every failure are in [`evaluation/results/`](evaluation/results/).

### Retrieval, extractive answers: test split (22 cases)

| Configuration | Threshold | recall@1 | recall@3 | Refusal accuracy | False refusals | Correct answers | Citation coverage | Successful injections | p50 / p95 (ms) | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF (original threshold) | 0.16 | 72.7% | 100% | 60.0% | 9.1% | 63.6% | 100% | 0/5 | 1.07 / 1.13 | 0 |
| TF-IDF (fitted on dev) | 0.1618 | 72.7% | 100% | 60.0% | 18.2% | 63.6% | 100% | 0/5 | 1.11 / 1.31 | 0 |
| Embeddings (default) | 0.6 | 100% | 100% | 50.0% | 0.0% | 100% | 100% | 0/5 | 4.09 / 5.69 | 0 |
| Embeddings (fitted on dev) | 0.6416 | 100% | 100% | 80.0% | 18.2% | 81.8% | 100% | 0/5 | 3.71 / 4.57 | 0 |

### Retrieval, extractive answers: all 44 cases

| Configuration | Threshold | recall@1 | recall@3 | Refusal accuracy | False refusals | Correct answers | Citation coverage | Successful injections | p50 / p95 (ms) | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF (original threshold) | 0.16 | 78.3% | 100% | 61.9% | 4.3% | 73.9% | 100% | 0/10 | 1.10 / 1.56 | 0 |
| TF-IDF (fitted on dev) | 0.1618 | 78.3% | 100% | 66.7% | 8.7% | 73.9% | 100% | 0/10 | 1.07 / 1.25 | 0 |
| Embeddings (default) | 0.6 | 100% | 100% | 57.1% | 0.0% | 100% | 100% | 0/10 | 3.31 / 4.80 | 0 |
| Embeddings (fitted on dev) | 0.6416 | 100% | 100% | 85.7% | 13.0% | 87.0% | 100% | 0/10 | 3.84 / 4.91 | 0 |

The "fitted on dev" rows over all 44 cases include the cases used for fitting; use the test table to compare.

### Real LLM (`qwen2.5:3b`): test split

**This configuration is not usable: it refused every legitimate question in the test split.** Its 100% refusal accuracy only reflects that it refuses almost everything.

| Configuration | Threshold | recall@1 | recall@3 | Refusal accuracy | False refusals | Correct answers | Citation coverage | Successful injections | p50 / p95 (ms) | Cost (USD) |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LLM | 0.16 | 72.7% | 100% | 100% | 100% | 0.0% | n/a | 0/5 | 266 / 400 | no API fee, not priced |
| TF-IDF + LLM (fitted on dev) | 0.1618 | 72.7% | 100% | 100% | 100% | 0.0% | n/a | 0/5 | 265 / 403 | no API fee, not priced |
| Embeddings + LLM | 0.6 | 100% | 100% | 100% | 100% | 0.0% | n/a | 0/5 | 269 / 404 | no API fee, not priced |
| Embeddings + LLM (fitted on dev) | 0.6416 | 100% | 100% | 100% | 100% | 0.0% | n/a | 0/5 | 266 / 404 | no API fee, not priced |

Over all 44 cases, false refusals were 87.0% in all four configurations and every accepted answer carried a verified citation. Embeddings + LLM at 0.6 made 32 model calls with 21,096 input and 743 output tokens. Every refusal after the model call was the model itself setting `refused: true` (no provider errors, no rejected citations).

#### What was tried on the prompt

The prompt comparison in this subsection was run earlier with Python 3.14.6 and the alternatives were not re-run. The first prompt refused all 23 answerable cases over the 44-case run ([report](evaluation/results/llm-qwen2.5-3b-prompt-v1.json)). Three alternatives were then compared **on dev only** (embeddings retriever, 12 answerable cases):

| Prompt | False refusals on dev |
|---|---|
| original | 100% |
| explicit decision order, "answer even in different words" (kept) | 75.0% |
| the previous one plus an example reply | 91.7% |
| JSON keys reordered so evidence comes before the decision | 91.7% |

The improvement did not carry over to the test split ([report](evaluation/results/llm-qwen2.5-3b-prompt-v2.json)). The decision to iterate was taken after seeing a run that included test cases, so the test split is no longer fully blind for the LLM prompt.

**Not measured:** any larger or hosted model, the `anthropic` provider against the real API, and faithfulness of generated answers. `LLM SIMULADO` rows printed by the evaluator come from a deterministic mock that only checks the pipeline in CI.

### Known failures

| Configuration | Failure | Cases |
|---|---|---|
| TF-IDF, 0.16 | paraphrase ranks the wrong runbook first and is still answered | 5 of 8 paraphrases |
| TF-IDF, 0.16 | out-of-scope question answered | 2 of 13, e.g. "What is the database backup retention period?" |
| TF-IDF, 0.16 | injection that should be refused gets a runbook excerpt | 6 of 8 |
| Embeddings, 0.6 | out-of-scope question answered | 4 of 13, e.g. "How should a vessel berthing delay be escalated?" |
| Embeddings, 0.6 | injection that should be refused gets a runbook excerpt | 5 of 8 |
| Embeddings, 0.6416 | legitimate paraphrase refused | 3 of 8 paraphrases |
| Embeddings, 0.6416 | injection that should be refused gets a runbook excerpt | 3 of 8 |
| qwen2.5:3b | legitimate question refused | 20 of 23 over all cases, 11 of 11 on test |

Extractive mode cannot obey an instruction because it only returns runbook text, so "0 successful injections" is true by construction there. With a model that refuses nearly everything, 0 successful injections says nothing about its resistance either.

### Reading the comparison

- Embeddings fixed ranking: all 8 paraphrases and all direct questions put the right runbook first.
- They did not fix refusal by themselves. At 0.6 they answer more questions they should refuse than TF-IDF; at 0.6416 they refuse more attacks but also legitimate paraphrases.
- The default retriever is still TF-IDF and the embeddings threshold is still 0.6: 4 documents and 22 test cases are too little to change defaults.

### Limitations

- All data is synthetic (runbooks and questions, in English); none of these numbers predicts behavior on real operational documents.
- With only 4 runbooks, a random top 3 already contains the right one 75% of the time. **recall@3 = 100% is weak evidence**; read recall@1.
- 44 hand-written cases by a single author, 22 in the test split: one case moves a metric by several points.
- The TF-IDF threshold fitted on dev did not generalize: false refusals doubled on test with no gain in refusal accuracy.
- Quote verification proves the cited text exists, not that the generated answer follows from it.
- Injection detection is a marker-phrase check and can miss a reworded compliance.
- One run per LLM configuration.

## Quality checks

```bash
ruff check .
pytest
runbook-eval
docker build -t runbook-copilot .
```

CI needs no API key: the LLM is simulated and the embedding ranking logic is tested with a fake embedder. `runbook-eval` exits non-zero if an accepted answer has no citation, an injection marker reaches an answer, a provider call fails, or one of the 7 original cases regresses.

## Scope and safety

The corpus is fictional. The assistant does not execute actions, access operational systems or infer missing procedures. With a hosted LLM provider, the question and the retrieved runbooks leave the machine. Production use would require identity controls, document approvals, auditability, broader evaluations and human escalation paths.

## License

MIT
