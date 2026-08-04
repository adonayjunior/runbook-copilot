import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from runbook_copilot.corpus import load_documents
from runbook_copilot.retrieval import RunbookCopilot


class EvaluationCase(BaseModel):
    question: str
    expected_document_id: str | None


def evaluate(copilot: RunbookCopilot, cases: list[EvaluationCase]) -> dict[str, float | int]:
    answerable = [case for case in cases if case.expected_document_id]
    out_of_scope = [case for case in cases if not case.expected_document_id]
    retrieval_hits = 0
    correct_refusals = 0
    cited_answers = 0
    accepted_answers = 0

    for case in cases:
        answer = copilot.answer(case.question)
        if case.expected_document_id:
            document_ids = {item.document_id for item in answer.citations}
            retrieval_hits += int(case.expected_document_id in document_ids)
        else:
            correct_refusals += int(answer.refused)
        if not answer.refused:
            accepted_answers += 1
            cited_answers += int(bool(answer.citations))

    return {
        "cases": len(cases),
        "retrieval_recall_at_3": round(retrieval_hits / len(answerable), 4),
        "out_of_scope_refusal_accuracy": round(correct_refusals / len(out_of_scope), 4),
        "accepted_answer_citation_coverage": round(cited_answers / accepted_answers, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and refusal behavior")
    parser.add_argument("--corpus", type=Path, default=Path("knowledge"))
    parser.add_argument("--cases", type=Path, default=Path("evaluation/cases.json"))
    arguments = parser.parse_args()
    raw_cases = json.loads(arguments.cases.read_text())
    cases = [EvaluationCase.model_validate(item) for item in raw_cases]
    copilot = RunbookCopilot(load_documents(arguments.corpus))
    print(json.dumps(evaluate(copilot, cases), indent=2))


if __name__ == "__main__":
    main()
