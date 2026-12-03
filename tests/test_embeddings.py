"""The ranking logic is tested with a fake embedder: no model download, no network."""

from pathlib import Path

import numpy as np
import pytest

from runbook_copilot.corpus import load_documents
from runbook_copilot.embeddings import EmbeddingRetriever
from runbook_copilot.factory import build_copilot
from runbook_copilot.retrieval import RunbookCopilot

ROOT = Path(__file__).parents[1]
KEYWORDS = ("privileged", "billing", "replay", "lane")


class KeywordEmbedder:
    def embed_documents(self, texts):
        return np.array([self.embed_query(text) for text in texts])

    def embed_query(self, text):
        return np.array([float(text.casefold().count(word)) for word in KEYWORDS])


@pytest.fixture
def retriever() -> EmbeddingRetriever:
    return EmbeddingRetriever(load_documents(ROOT / "knowledge"), KeywordEmbedder())


def test_ranks_by_cosine_similarity(retriever) -> None:
    ranking = retriever.search("replay replay", 3)
    assert ranking[0].document_id == "event-replay"
    assert len(ranking) == 3
    assert ranking[0].score >= ranking[1].score


def test_zero_vector_is_refused_instead_of_crashing(retriever) -> None:
    copilot = RunbookCopilot(retriever.documents, retriever=retriever)
    assert copilot.answer("chocolate cake").refused


def test_unknown_configuration_is_rejected() -> None:
    documents = load_documents(ROOT / "knowledge")
    with pytest.raises(ValueError, match="Unknown retriever"):
        build_copilot(documents, {"RETRIEVER": "magic"})
    with pytest.raises(ValueError, match="Unknown ANSWER_MODE"):
        build_copilot(documents, {"ANSWER_MODE": "magic"})
