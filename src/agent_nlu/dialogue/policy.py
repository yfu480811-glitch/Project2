"""Dialogue policy: ask missing required slots or call tool."""

from __future__ import annotations

from dataclasses import dataclass

from agent_nlu.dialogue.state import DialogueState
from agent_nlu.schema import ToolCall

REQUIRED_SLOTS: dict[str, list[str]] = {
    "get_weather": ["city"],
    "set_alarm": ["time"],
    "control_device": ["device", "action"],
}

SLOT_QUESTIONS: dict[str, str] = {
    "city": "请问你想查询哪个城市？",
    "time": "请问具体几点？",
    "device": "请问要控制哪个设备？",
    "action": "请问你想执行什么操作（打开/关闭/调高/调低）？",
}


@dataclass
class AskClarification:
    slot: str
    question: str


@dataclass
class CallTool:
    tool_call: ToolCall


@dataclass
class GuideReply:
    text: str


PolicyAction = AskClarification | CallTool | GuideReply


def decide_next_action(state: DialogueState) -> PolicyAction:
    """Decide next action based on current state."""
    intent = state.current_intent
    if intent == "unknown":
        return GuideReply(text="我可以帮你查天气、设闹钟、播放音乐或控制设备。")

    required = REQUIRED_SLOTS.get(intent, [])
    for slot in required:
        if not state.slots.get(slot):
            return AskClarification(
                slot=slot, question=SLOT_QUESTIONS.get(slot, "请补充信息。")
            )

    return CallTool(tool_call=ToolCall(tool_name=intent, arguments=dict(state.slots)))
