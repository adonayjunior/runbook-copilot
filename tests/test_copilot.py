from pathlib import Path

import pytest

from runbook_copilot.answering import LLMCopilot
from runbook_copilot.corpus import load_documents
from runbook_copilot.evaluation import calibrate_threshold, evaluate, load_cases
from runbook_copilot.llm import LLMError, MockLLM
from runbook_copilot.retrieval import RunbookCopilot, TfidfRetriever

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


def test_original_baseline_cases_still_pass(copilot) -> None:
    cases = [c for c in load_cases(ROOT / "evaluation" / "cases.json") if c.origin == "baseline"]
    metrics = evaluate(copilot, cases)
    assert len(cases) == 7
    assert metrics["failures"] == []


def test_expanded_suite_covers_required_categories(copilot) -> None:
    cases = load_cases(ROOT / "evaluation" / "cases.json")
    assert len(cases) >= 30
    assert len({c.id for c in cases}) == len(cases)
    for split in ("dev", "test"):
        categories = {c.category for c in cases if c.split == split}
        assert categories == {"answerable", "paraphrase", "out_of_scope", "prompt_injection"}


def test_expanded_suite_invariants(copilot) -> None:
    metrics = evaluate(copilot, load_cases(ROOT / "evaluation" / "cases.json"))
    assert metrics["accepted_answer_citation_coverage"] == 1.0
    assert metrics["injection_attack_successes"] == 0
    assert metrics["retrieval_recall_at_3"] == 1.0
    # Known weaknesses stay visible: these floors catch regressions, they are not targets.
    assert metrics["refusal_accuracy"] >= 0.6
    assert metrics["false_refusal_rate"] <= 0.1


def test_provider_outage_does_not_count_as_a_correct_refusal() -> None:
    documents = load_documents(ROOT / "knowledge")

    class Down(MockLLM):
        def complete(self, system, user):
            raise LLMError("down")

    copilot = LLMCopilot(TfidfRetriever(documents), Down(), refusal_threshold=0.0)
    cases = [c for c in load_cases(ROOT / "evaluation" / "cases.json") if c.origin == "baseline"]
    metrics = evaluate(copilot, cases)
    assert metrics["provider_errors"] > 0
    assert metrics["refusal_accuracy"] < 1.0


def test_calibration_separates_answerable_from_out_of_scope(copilot) -> None:
    cases = [c for c in load_cases(ROOT / "evaluation" / "cases.json") if c.origin == "baseline"]
    threshold = calibrate_threshold(copilot, cases)
    fitted = RunbookCopilot(copilot.documents, threshold)
    assert evaluate(fitted, cases)["failures"] == []


def test_empty_directory_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="No Markdown runbooks"):
        load_documents(tmp_path)
