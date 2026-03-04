"""FastAPI service entrypoint."""

from __future__ import annotations

from fastapi import FastAPI

from .config import get_settings
from .dialogue.manager import DialogueManager

settings = get_settings()
manager = DialogueManager.from_settings(settings)
app = FastAPI(title=settings.app_name, debug=settings.app_debug)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness endpoint."""
    return {"status": "ok", "service": settings.app_name, "env": settings.app_env}


@app.post("/chat")
def chat(payload: dict[str, str]) -> dict[str, str]:
    conversation_id = payload.get("conversation_id", "default")
    text = payload.get("text", "")
    reply, _tool = manager.handle(conversation_id, text)
    return {"conversation_id": conversation_id, "reply": reply}


@app.post("/reset")
def reset(payload: dict[str, str]) -> dict[str, object]:
    conversation_id = payload.get("conversation_id", "default")
    manager.reset(conversation_id)
    return {"ok": True, "conversation_id": conversation_id}
