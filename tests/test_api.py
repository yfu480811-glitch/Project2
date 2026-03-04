"""API tests for chat/reset endpoints."""

from fastapi.testclient import TestClient

from agent_nlu.service import app


def test_alarm_multi_turn_chat_flow() -> None:
    client = TestClient(app)
    cid = "api-c1"

    r1 = client.post("/chat", json={"conversation_id": cid, "text": "帮我设个闹钟"})
    assert r1.status_code == 200
    reply1 = r1.json()["reply"]
    assert "请问" in reply1 or "几点" in reply1

    r2 = client.post("/chat", json={"conversation_id": cid, "text": "明天早上7点半"})
    assert r2.status_code == 200
    reply2 = r2.json()["reply"]
    assert "闹钟已设置" in reply2


def test_reset_endpoint() -> None:
    client = TestClient(app)
    cid = "api-c2"
    res = client.post("/reset", json={"conversation_id": cid})
    assert res.status_code == 200
    payload = res.json()
    assert payload["ok"] is True
    assert payload["conversation_id"] == cid
