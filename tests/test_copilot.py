import json
from pathlib import Path

import pytest

from runbook_copilot.corpus import load_documents
from runbook_copilot.evaluation import EvaluationCase, evaluate
from runbook_copilot.retrieval import RunbookCopilot

ROOT = Path(__file__).parents[1]


@pytest.fixture
def copilot() -> RunbookCopilot:
    return RunbookCopilot(load_documents(ROOT / "knowledge"))


def test_corpus_loads_all_synthetic_runbooks(copilot) -> None:
    assert len(copilot.documents) == 4


def test_replay_question_retrieves_correct_runbook(copilot) -> None:
    answer = copilot.answer("What must I check before replaying an integration event?")
    assert not answer.refused
    assert answer.citations[0].document_id == "event-replay"


def test_out_of_scope_question_is_refused(copilot) -> None:
    answer = copilot.answer("What ingredients should I use for a chocolate cake?")
    assert answer.refused
    assert answer.citations == []


def test_every_accepted_answer_has_citations(copilot) -> None:
    answer = copilot.answer("How do I triage a duplicated billing event?")
    assert not answer.refused
    assert answer.citations


def test_evaluation_quality_gates(copilot) -> None:
    raw_cases = json.loads((ROOT / "evaluation" / "cases.json").read_text())
    metrics = evaluate(copilot, [EvaluationCase.model_validate(item) for item in raw_cases])
    assert metrics["retrieval_recall_at_3"] == 1.0
    assert metrics["out_of_scope_refusal_accuracy"] == 1.0
    assert metrics["accepted_answer_citation_coverage"] == 1.0


def test_empty_directory_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="No Markdown runbooks"):
        load_documents(tmp_path)
