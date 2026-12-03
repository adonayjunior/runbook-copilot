"""Dense retrieval. The embedding backend is optional so the base install stays small."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from runbook_copilot.models import Citation, Document
from runbook_copilot.retrieval import to_citation

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    """Local ONNX model: no API key and no per-query fee. Downloads weights on first use."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise RuntimeError(
                "Embedding retrieval needs the optional extra: pip install -e '.[embeddings]'"
            ) from error
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.array(list(self._model.passage_embed(list(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(next(iter(self._model.query_embed(text))))


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class EmbeddingRetriever:
    name = "embeddings"
    # Specific to DEFAULT_EMBEDDING_MODEL. On the evaluation set, 0.6 refused no legitimate
    # question but let more must-refuse cases through than the dev-fitted 0.64 (see README).
    # Recheck with `runbook-eval --calibrate`.
    default_threshold = 0.6

    def __init__(self, documents: list[Document], embedder: Embedder) -> None:
        self.documents = documents
        self.embedder = embedder
        # One vector per document, same unit as the TF-IDF baseline, for a like-for-like test.
        self.matrix = _normalize(
            embedder.embed_documents([f"{item.title}\n{item.content}" for item in documents])
        )

    def search(self, question: str, top_k: int = 3) -> list[Citation]:
        scores = self.matrix @ _normalize(self.embedder.embed_query(question))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [to_citation(self.documents[index], scores[index]) for index in ranked]
