# Product brief

## Problem

During incidents, people lose time searching across procedures and may act on memory. A retrieval assistant can reduce search time, but a confident unsupported answer can make the incident worse.

## Product principle

Evidence comes before fluency. The MVP returns an extractive answer with citations or refuses when retrieval confidence is below the threshold.

## Users and jobs

- **On-call engineer:** find the relevant procedure without scanning every document.
- **Shift supervisor:** verify that guidance came from an approved runbook.
- **Knowledge owner:** identify unanswered questions and missing documentation.

## MVP measures

- Retrieval recall@3 on answerable evaluation cases.
- Refusal accuracy on known out-of-scope cases.
- Citation coverage for every accepted answer.
- Search latency and unanswered-question rate in a controlled pilot.

## Guardrails

- Synthetic public corpus only; no confidential procedures.
- No answer without a citation.
- Refusal is preferred to unsupported inference.
- Guidance does not execute operational actions.
- Production use would require access control, document lifecycle governance and audit logs.

## Roadmap hypothesis

1. Establish the deterministic sparse-retrieval baseline.
2. Collect anonymized failure queries and expand evaluations.
3. Compare embeddings against the baseline.
4. Add a generative synthesis layer only if it improves task outcomes without weakening citation fidelity.
