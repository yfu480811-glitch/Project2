"""Dialogue state tracking with slot inheritance."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_nlu.schema import NLUResult


@dataclass
class DialogueState:
    """State container for one conversation."""

    current_intent: str = "unknown"
    slots: dict[str, str] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    intent_switch_threshold: float = 0.65
    max_history_turns: int = 10

    def append_history(self, role: str, text: str) -> None:
        self.history.append({"role": role, "text": text})
        if len(self.history) > self.max_history_turns * 2:
            self.history = self.history[-self.max_history_turns * 2 :]

    def update_with_nlu(self, nlu: NLUResult) -> None:
        """Update intent and merge slots with inheritance behavior."""
        should_switch = (
            nlu.intent != self.current_intent
            and nlu.intent != "unknown"
            and nlu.confidence >= self.intent_switch_threshold
        )
        if should_switch:
            self.current_intent = nlu.intent
            self.slots = {}
        elif self.current_intent == "unknown" and nlu.intent != "unknown":
            self.current_intent = nlu.intent

        merged = dict(self.slots)
        for key, value in nlu.slots.items():
            merged[key] = str(value)
        self.slots = merged
