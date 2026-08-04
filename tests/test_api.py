from pathlib import Path

from fastapi.testclient import TestClient

from runbook_copilot.api import create_app

ROOT = Path(__file__).parents[1]
client = TestClient(create_app(ROOT / "knowledge"))


def test_health_reports_loaded_documents() -> None:
    assert client.get("/health").json() == {"status": "ok", "documents": 4}


def test_ask_returns_answer_with_source() -> None:
    response = client.post("/ask", json={"question": "How should I handle a lane outage?"})
    assert response.status_code == 200
    assert response.json()["citations"]
