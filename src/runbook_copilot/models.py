from pydantic import BaseModel, Field


class Document(BaseModel):
    document_id: str
    title: str
    content: str


class Citation(BaseModel):
    document_id: str
    title: str
    excerpt: str
    score: float


class CopilotAnswer(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[Citation]


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
