"""Function-calling tool registry."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from agent_nlu.tools import impl

REQUIRED_SLOTS: dict[str, list[str]] = {
    "get_weather": ["city"],
    "set_alarm": ["time"],
    "control_device": ["device", "action"],
    "play_music": [],
}

TIME_PATTERN = re.compile(r"^\d{2}:\d{2}$")


@dataclass
class ToolResult:
    ok: bool
    message: str
    data: dict[str, Any]


class ToolRegistry:
    """Intent -> callable tool executor with validation."""

    def __init__(self) -> None:
        self._registry: dict[str, Callable[..., dict[str, object]]] = {
            "get_weather": impl.get_weather,
            "set_alarm": impl.set_alarm,
            "play_music": impl.play_music,
            "control_device": impl.control_device,
        }

    def validate(self, intent: str, slots: dict[str, Any]) -> ToolResult | None:
        required = REQUIRED_SLOTS.get(intent, [])
        missing = [name for name in required if not slots.get(name)]
        if missing:
            return ToolResult(
                ok=False, message=f"缺少必要槽位: {', '.join(missing)}", data={}
            )

        if intent == "set_alarm" and "time" in slots:
            time_value = str(slots["time"])
            if not TIME_PATTERN.match(time_value):
                return ToolResult(
                    ok=False,
                    message="时间格式非法，应为 HH:MM",
                    data={"time": time_value},
                )
        return None

    def execute(self, intent: str, slots: dict[str, Any]) -> ToolResult:
        if intent not in self._registry:
            return ToolResult(ok=False, message=f"不支持的意图: {intent}", data={})

        error = self.validate(intent, slots)
        if error is not None:
            return error

        result = self._registry[intent](**slots)
        data_obj = result.get("data", {})
        data = data_obj if isinstance(data_obj, dict) else {}
        return ToolResult(
            ok=bool(result.get("ok", False)),
            message=str(result.get("message", "")),
            data=data,
        )
