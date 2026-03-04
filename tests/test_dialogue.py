"""Dialogue manager tests for DST + policy chain."""

from __future__ import annotations

import json
from pathlib import Path

from agent_nlu.dialogue.manager import DialogueManager
from agent_nlu.nlu.regex_nlu import RegexNLU


def test_missing_slot_followup_then_call_tool() -> None:
    manager = DialogueManager(nlu=RegexNLU())
    conv_id = "c1"

    assistant1, tool1 = manager.handle(conv_id, "帮我设个闹钟")
    assert tool1 is None
    assert "几点" in assistant1 or "time" in assistant1 or "请问" in assistant1

    assistant2, tool2 = manager.handle(conv_id, "明天早上7点半")
    assert tool2 is not None
    assert tool2.tool_name == "set_alarm"
    assert tool2.arguments.get("time") == "07:30"
    assert "闹钟已设置" in assistant2


def test_weather_slot_inheritance_city() -> None:
    manager = DialogueManager(nlu=RegexNLU())
    conv_id = "c2"

    _assistant1, tool1 = manager.handle(conv_id, "查北京天气")
    assert tool1 is not None
    assert tool1.tool_name == "get_weather"
    assert tool1.arguments.get("city") == "北京"

    _assistant2, tool2 = manager.handle(conv_id, "明天呢？")
    assert tool2 is not None
    assert tool2.tool_name == "get_weather"
    assert tool2.arguments.get("city") == "北京"
    assert tool2.arguments.get("date") == "明天"


def test_dialogue_dataset_sample_runs() -> None:
    manager = DialogueManager(nlu=RegexNLU())
    path = Path("data/dialogue_test.jsonl")
    assert path.exists()

    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= 5:
                break
            rows.append(json.loads(line))

    assert rows
    got_tool = False
    for row in rows:
        conv_id = str(row["conversation_id"])
        turns = row["turns"]
        assert isinstance(turns, list)
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            if turn.get("role") != "user":
                continue
            _assistant, tool = manager.handle(conv_id, str(turn.get("text", "")))
            if tool is not None:
                got_tool = True
    assert got_tool
