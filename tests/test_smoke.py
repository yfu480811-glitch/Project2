"""Smoke tests for project bootstrap."""

from fastapi.testclient import TestClient

from agent_nlu import Settings
from agent_nlu.service import app


def test_imports() -> None:
    settings = Settings()
    assert settings.app_name == "agent_nlu"


def test_health() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
