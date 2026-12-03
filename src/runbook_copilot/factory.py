"""Builds a copilot from environment variables."""

import os
from collections.abc import Mapping

from runbook_copilot.answering import LLMCopilot
from runbook_copilot.llm import build_llm
from runbook_copilot.models import Document
from runbook_copilot.retrieval import Retriever, RunbookCopilot, TfidfRetriever


def build_retriever(
    name: str, documents: list[Document], environment: Mapping[str, str] | None = None
) -> Retriever:
    env = os.environ if environment is None else environment
    if name == "tfidf":
        return TfidfRetriever(documents)
    if name == "embeddings":
        from runbook_copilot.embeddings import (
            DEFAULT_EMBEDDING_MODEL,
            EmbeddingRetriever,
            FastEmbedEmbedder,
        )

        model = env.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        return EmbeddingRetriever(documents, FastEmbedEmbedder(model))
    raise ValueError(f"Unknown retriever: {name!r} (tfidf, embeddings)")


def build_copilot(
    documents: list[Document], environment: Mapping[str, str] | None = None
) -> RunbookCopilot:
    env = os.environ if environment is None else environment
    retriever = build_retriever(env.get("RETRIEVER", "tfidf"), documents, env)
    raw_threshold = env.get("REFUSAL_THRESHOLD")
    threshold = float(raw_threshold) if raw_threshold else None
    mode = env.get("ANSWER_MODE", "extractive")
    if mode == "extractive":
        return RunbookCopilot(documents, threshold, retriever)
    if mode == "llm":
        return LLMCopilot(retriever, build_llm(env), threshold)
    raise ValueError(f"Unknown ANSWER_MODE: {mode!r} (extractive, llm)")
