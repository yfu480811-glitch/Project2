"""Regex/keyword based NLU baseline."""

from __future__ import annotations

import re

from agent_nlu.nlu.base import BaseNLU
from agent_nlu.schema import NLUResult

_CITY_RE = re.compile(r"(北京|上海|广州|深圳|杭州|成都|武汉|西安)")
_DATE_RE = re.compile(r"(今天|明天|后天|周[一二三四五六日天])")
_TIME_RE = re.compile(
    r"(\d{1,2}:\d{2}|\d{1,2}点半|\d{1,2}点|早上\d{1,2}点半|晚上\d{1,2}点半|明早\d{1,2}点半)"
)
_LABEL_RE = re.compile(r"(?:标签|叫我|提醒我)([\u4e00-\u9fa5]{1,8})")
_DEVICE_RE = re.compile(r"(空调|灯|加湿器|窗帘|电视|风扇)")
_ROOM_RE = re.compile(r"(客厅|卧室|书房|厨房)")
_VALUE_RE = re.compile(r"(\d{1,2}度|\d{1,3}%|最小|最大)")


class RegexNLU(BaseNLU):
    """Rule-based intent + slot extractor."""

    def predict(self, text: str, context: list[str] | None = None) -> NLUResult:
        _ = context
        intent = self._predict_intent(text)
        slots = self._extract_slots(intent, text)
        tokens = [ch for ch in text if not ch.isspace()]
        bio_tags = self._build_bio(tokens, slots)
        confidence = 0.92 if intent != "unknown" else 0.35
        return NLUResult(
            text=text,
            intent=intent,
            confidence=confidence,
            slots=slots,
            tokens=tokens,
            bio_tags=bio_tags,
        )

    def _predict_intent(self, text: str) -> str:
        if any(k in text for k in ["天气", "气温", "下雨", "温度"]):
            return "get_weather"
        if any(k in text for k in ["闹钟", "提醒", "叫醒", "定个"]):
            return "set_alarm"
        if any(
            k in text
            for k in ["播放", "放歌", "音乐", "来首", "来一首", "放一首", "听歌"]
        ):
            return "play_music"
        if any(k in text for k in ["打开", "关闭", "调高", "调低", "设为", "控制"]):
            return "control_device"
        return "unknown"

    def _extract_slots(self, intent: str, text: str) -> dict[str, str]:
        slots: dict[str, str] = {}
        if intent == "get_weather":
            if (m := _CITY_RE.search(text)) is not None:
                slots["city"] = m.group(1)
            if (m := _DATE_RE.search(text)) is not None:
                slots["date"] = m.group(1)
        elif intent == "set_alarm":
            if (m := _TIME_RE.search(text)) is not None:
                slots["time"] = m.group(1)
            if (m := _DATE_RE.search(text)) is not None:
                slots["date"] = m.group(1)
            if (m := _LABEL_RE.search(text)) is not None:
                slots["label"] = m.group(1)
        elif intent == "play_music":
            if "的" in text and "播放" in text:
                prefix = text.split("播放", maxsplit=1)[-1]
                if "的" in prefix:
                    artist, song = prefix.split("的", maxsplit=1)
                    if artist:
                        slots["artist"] = artist
                    if song:
                        slots["song"] = song
            elif "来一首" in text or "放一首" in text:
                slots["song"] = text.split("首", maxsplit=1)[-1]
        elif intent == "control_device":
            if (m := _DEVICE_RE.search(text)) is not None:
                slots["device"] = m.group(1)
            if (m := _ROOM_RE.search(text)) is not None:
                slots["room"] = m.group(1)
            for action in ["打开", "关闭", "调高", "调低"]:
                if action in text:
                    slots["action"] = action
                    break
            if (m := _VALUE_RE.search(text)) is not None:
                slots["value"] = m.group(1)
        else:
            if (m := _CITY_RE.search(text)) is not None:
                slots["city"] = m.group(1)
            if (m := _DATE_RE.search(text)) is not None:
                slots["date"] = m.group(1)
            if (m := _TIME_RE.search(text)) is not None:
                slots["time"] = m.group(1)
            if (m := _DEVICE_RE.search(text)) is not None:
                slots["device"] = m.group(1)
            for action in ["打开", "关闭", "调高", "调低"]:
                if action in text:
                    slots["action"] = action
                    break
        return slots

    def _build_bio(self, tokens: list[str], slots: dict[str, str]) -> list[str]:
        tags = ["O"] * len(tokens)
        text = "".join(tokens)
        for slot_name, slot_value in slots.items():
            start = text.find(slot_value)
            if start < 0:
                continue
            tags[start] = f"B-{slot_name}"
            for idx in range(start + 1, start + len(slot_value)):
                if idx < len(tags):
                    tags[idx] = f"I-{slot_name}"
        return tags
