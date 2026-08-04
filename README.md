# Runbook Copilot

[![build](https://github.com/adonayjunior/runbook-copilot/actions/workflows/build.yml/badge.svg)](https://github.com/adonayjunior/runbook-copilot/actions/workflows/build.yml)

A citation-first assistant for synthetic operational runbooks. It establishes a transparent retrieval and evaluation baseline **before** adding a generative model.

## Product position

The risky part of an operational copilot is not producing fluent text; it is knowing when the available evidence is insufficient. This MVP therefore has three non-negotiable behaviors:

1. Accepted answers contain source citations.
2. Low-confidence questions are refused.
3. Retrieval and refusal behavior are covered by an offline evaluation set.

See the [product brief](docs/product-brief.md) for users, metrics, guardrails and roadmap hypotheses.

## How it works

```text
question
   |
word + character TF-IDF retrieval
   |
confidence threshold
   +--> insufficient evidence -> refusal
   +--> sufficient evidence -> extractive answer + ranked citations
```

The hybrid sparse baseline is deterministic, inexpensive and easy to inspect. A future embedding or LLM layer must beat this baseline on evaluated task outcomes.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
runbook-eval
uvicorn runbook_copilot.api:app --reload
```

Open <http://localhost:8000/docs> and use `POST /ask`.

## Evaluation

The checked-in suite contains five answerable and two deliberately out-of-scope questions. CI requires:

- Retrieval recall@3: **100%**
- Out-of-scope refusal accuracy: **100%**
- Citation coverage on accepted answers: **100%**

These results describe only the small synthetic evaluation set; they are not evidence of production readiness.

## Quality checks

```bash
ruff check .
pytest
runbook-eval
docker build -t runbook-copilot .
```

## Scope and safety

The corpus is fictional. The assistant does not execute actions, access operational systems or infer missing procedures. Production use would require identity controls, document approvals, auditability, broader evaluations and human escalation paths.

## License

MIT
