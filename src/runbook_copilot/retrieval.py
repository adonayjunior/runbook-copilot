import re
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from runbook_copilot.models import Citation, CopilotAnswer, Document

REFUSAL_MESSAGE = (
    "I could not find enough evidence in the available runbooks. "
    "Escalate to the responsible operator instead of inferring a procedure."
)


def _first_actionable_excerpt(content: str, limit: int = 420) -> str:
    compact = re.sub(r"\s+", " ", content).strip()
    return compact if len(compact) <= limit else f"{compact[: limit - 1].rstrip()}…"


def to_citation(document: Document, score: float) -> Citation:
    return Citation(
        document_id=document.document_id,
        title=document.title,
        excerpt=_first_actionable_excerpt(document.content),
        score=round(float(score), 4),
    )


def refusal(question: str, reason: str) -> CopilotAnswer:
    return CopilotAnswer(
        question=question,
        answer=REFUSAL_MESSAGE,
        refused=True,
        citations=[],
        refusal_reason=reason,
    )


class Retriever(Protocol):
    """Ranks documents. Scores are only comparable within the same retriever."""

    name: str
    default_threshold: float
    documents: list[Document]

    def search(self, question: str, top_k: int = 3) -> list[Citation]: ...


class TfidfRetriever:
    name = "tfidf"
    default_threshold = 0.16

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        corpus = [f"{item.title} {item.content}" for item in documents]
        self.word_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.word_matrix = self.word_vectorizer.fit_transform(corpus)
        self.char_matrix = self.char_vectorizer.fit_transform(corpus)

    def search(self, question: str, top_k: int = 3) -> list[Citation]:
        word_query = self.word_vectorizer.transform([question])
        char_query = self.char_vectorizer.transform([question])
        scores = 0.7 * cosine_similarity(word_query, self.word_matrix)[0]
        scores += 0.3 * cosine_similarity(char_query, self.char_matrix)[0]
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            to_citation(self.documents[index], scores[index])
            for index in ranked
            if scores[index] > 0
        ]


class RunbookCopilot:
    """Extractive answering: returns the best runbook excerpt or refuses."""

    def __init__(
        self,
        documents: list[Document],
        refusal_threshold: float | None = None,
        retriever: Retriever | None = None,
    ) -> None:
        self.documents = documents
        self.retriever = retriever or TfidfRetriever(documents)
        self.refusal_threshold = (
            self.retriever.default_threshold if refusal_threshold is None else refusal_threshold
        )

    def search(self, question: str, top_k: int = 3) -> list[Citation]:
        return self.retriever.search(question, top_k)

    def has_enough_evidence(self, citations: list[Citation]) -> bool:
        return bool(citations) and citations[0].score >= self.refusal_threshold

    def answer(self, question: str, top_k: int = 3) -> CopilotAnswer:
        citations = self.search(question, top_k)
        if not self.has_enough_evidence(citations):
            return refusal(question, "low_retrieval_score")
        return CopilotAnswer(
            question=question,
            answer=citations[0].excerpt,
            refused=False,
            citations=citations,
        )
