"""Core schemas for NLU, DST and tool-calling."""

from typing import Any

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """A structured tool invocation request."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class NLUResult(BaseModel):
    """NLU output for one user turn."""

    text: str
    intent: str = Field(default="unknown")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    slots: dict[str, Any] = Field(default_factory=dict)
    tool_call: ToolCall | None = Field(default=None)
    tokens: list[str] | None = Field(default=None)
    bio_tags: list[str] | None = Field(default=None)


class DialogueState(BaseModel):
    """Dialogue state tracking container."""

    turn_id: int = Field(default=0, ge=0)
    history: list[str] = Field(default_factory=list)
    inherited_slots: dict[str, Any] = Field(default_factory=dict)

    def apply_turn(self, user_text: str, nlu: NLUResult) -> "DialogueState":
        """Update state by inheriting slots and appending history."""
        self.turn_id += 1
        self.history.append(user_text)
        self.inherited_slots.update(nlu.slots)
        return self
