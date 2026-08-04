import os
from pathlib import Path

from fastapi import FastAPI

from runbook_copilot.corpus import load_documents
from runbook_copilot.models import CopilotAnswer, QuestionRequest
from runbook_copilot.retrieval import RunbookCopilot


def create_app(corpus_path: Path | None = None) -> FastAPI:
    directory = corpus_path or Path(os.getenv("RUNBOOK_PATH", "knowledge"))
    copilot = RunbookCopilot(load_documents(directory))
    app = FastAPI(title="Runbook Copilot", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, str | int]:
        return {"status": "ok", "documents": len(copilot.documents)}

    @app.post("/ask", response_model=CopilotAnswer)
    def ask(request: QuestionRequest) -> CopilotAnswer:
        return copilot.answer(request.question, request.top_k)

    return app


app = create_app()
