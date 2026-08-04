import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from runbook_copilot.models import Citation, CopilotAnswer, Document


def _first_actionable_excerpt(content: str, limit: int = 420) -> str:
    compact = re.sub(r"\s+", " ", content).strip()
    return compact if len(compact) <= limit else f"{compact[: limit - 1].rstrip()}…"


class RunbookCopilot:
    def __init__(self, documents: list[Document], refusal_threshold: float = 0.16) -> None:
        self.documents = documents
        self.refusal_threshold = refusal_threshold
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
            Citation(
                document_id=self.documents[index].document_id,
                title=self.documents[index].title,
                excerpt=_first_actionable_excerpt(self.documents[index].content),
                score=round(float(scores[index]), 4),
            )
            for index in ranked
            if scores[index] > 0
        ]

    def answer(self, question: str, top_k: int = 3) -> CopilotAnswer:
        citations = self.search(question, top_k)
        if not citations or citations[0].score < self.refusal_threshold:
            return CopilotAnswer(
                question=question,
                answer=(
                    "I could not find enough evidence in the available runbooks. "
                    "Escalate to the responsible operator instead of inferring a procedure."
                ),
                refused=True,
                citations=[],
            )
        return CopilotAnswer(
            question=question,
            answer=citations[0].excerpt,
            refused=False,
            citations=citations,
        )
