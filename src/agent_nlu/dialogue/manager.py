"""Dialogue manager with DST + policy + function calling."""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_nlu.config import Settings
from agent_nlu.dialogue.policy import (
    AskClarification,
    CallTool,
    GuideReply,
    decide_next_action,
)
from agent_nlu.dialogue.response import (
    render_ask_clarification,
    render_guide_reply,
    render_tool_result,
)
from agent_nlu.dialogue.state import DialogueState
from agent_nlu.nlu.base import BaseNLU
from agent_nlu.nlu.regex_nlu import RegexNLU
from agent_nlu.nlu.student import StudentNLU, normalize_time
from agent_nlu.schema import ToolCall
from agent_nlu.tools.registry import ToolRegistry


@dataclass
class DialogueManager:
    """In-memory conversation state manager."""

    nlu: BaseNLU
    registry: ToolRegistry = field(default_factory=ToolRegistry)
    states: dict[str, DialogueState] = field(default_factory=dict)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "DialogueManager":
        cfg = settings or Settings()
        if cfg.nlu_backend == "student":
            nlu: BaseNLU = StudentNLU(
                intent_model_name_or_path=cfg.intent_model_name_or_path,
                slot_model_name_or_path=cfg.slot_model_name_or_path,
            )
        else:
            nlu = RegexNLU()
        return cls(nlu=nlu)

    def get_state(self, conversation_id: str) -> DialogueState:
        if conversation_id not in self.states:
            self.states[conversation_id] = DialogueState()
        return self.states[conversation_id]

    def reset(self, conversation_id: str) -> None:
        self.states.pop(conversation_id, None)

    def handle(
        self, conversation_id: str, user_text: str
    ) -> tuple[str, ToolCall | None]:
        state = self.get_state(conversation_id)
        state.append_history("user", user_text)

        context = [h["text"] for h in state.history if h["role"] == "user"]
        nlu = self.nlu.predict(user_text, context=context)
        state.update_with_nlu(nlu)

        action = decide_next_action(state)
        if isinstance(action, AskClarification):
            assistant_text = render_ask_clarification(action)
            tool_call = None
        elif isinstance(action, CallTool):
            call = action.tool_call
            if call.tool_name == "set_alarm" and "time" in call.arguments:
                call.arguments["time"] = normalize_time(str(call.arguments["time"]))
                state.slots["time"] = str(call.arguments["time"])

            result = self.registry.execute(call.tool_name, call.arguments)
            assistant_text = render_tool_result(result)
            tool_call = call if result.ok else None
        elif isinstance(action, GuideReply):
            assistant_text = render_guide_reply(action)
            tool_call = None
        else:  # pragma: no cover
            assistant_text = "抱歉，我暂时无法处理。"
            tool_call = None

        state.append_history("assistant", assistant_text)
        return assistant_text, tool_call
