"""Baseline NLU tests for regex backend."""

from agent_nlu.nlu.regex_nlu import RegexNLU


def test_regex_nlu_cases() -> None:
    nlu = RegexNLU()
    cases = [
        ("北京明天天气怎么样", "get_weather", {"city": "北京", "date": "明天"}),
        ("查一下上海天气", "get_weather", {"city": "上海"}),
        ("帮我设置明天7点半闹钟", "set_alarm", {"date": "明天", "time": "7点半"}),
        ("请提醒我08:00开会", "set_alarm", {"time": "08:00"}),
        ("播放周杰伦的夜曲", "play_music", {"artist": "周杰伦", "song": "夜曲"}),
        ("放一首稻香", "play_music", {"song": "稻香"}),
        (
            "把客厅空调打开",
            "control_device",
            {"room": "客厅", "device": "空调", "action": "打开"},
        ),
        (
            "关闭卧室灯",
            "control_device",
            {"room": "卧室", "device": "灯", "action": "关闭"},
        ),
        (
            "把空调调高到24度",
            "control_device",
            {"device": "空调", "action": "调高", "value": "24度"},
        ),
        ("你会做什么", "unknown", {}),
    ]

    for text, expected_intent, expected_slots in cases:
        pred = nlu.predict(text)
        assert pred.intent == expected_intent
        for key, value in expected_slots.items():
            assert pred.slots.get(key) == value
