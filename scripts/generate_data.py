"""Generate reproducible synthetic Chinese NLU datasets."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

INTENTS = ["get_weather", "set_alarm", "play_music", "control_device", "unknown"]
REQUIRED_SLOTS: dict[str, set[str]] = {
    "get_weather": {"city"},
    "set_alarm": {"time"},
    "play_music": set(),
    "control_device": {"device", "action"},
    "unknown": set(),
}

CITIES = ["北京", "上海", "广州", "深圳", "杭州"]
DATES = ["今天", "明天", "后天", "周末"]
TIMES = ["07:30", "08:00", "18:20", "21:45"]
LABELS = ["起床", "开会", "吃药", "健身"]
SONGS = ["夜曲", "稻香", "晴天", "演员"]
ARTISTS = ["周杰伦", "林俊杰", "薛之谦", "王菲"]
DEVICES = ["空调", "灯", "加湿器", "窗帘"]
ROOMS = ["客厅", "卧室", "书房", "厨房"]
ACTIONS = ["打开", "关闭", "调高", "调低"]
VALUES = ["20度", "24度", "30%", "50%"]
UNKNOWN_TEXTS = ["你会做什么", "给我讲个笑话", "随便聊聊", "今天天气如何啊啊"]


def tokenize(text: str) -> list[str]:
    """Tokenize by non-space character for reproducibility."""
    return [ch for ch in text if not ch.isspace()]


def build_bio_tags(tokens: list[str], slots: dict[str, str]) -> list[str]:
    """Build BIO tags on character-level tokens."""
    tags = ["O"] * len(tokens)
    text = "".join(tokens)

    occupied: set[int] = set()
    for slot_name, slot_value in slots.items():
        start = text.find(slot_value)
        if start < 0:
            continue
        end = start + len(slot_value)
        if any(idx in occupied for idx in range(start, end)):
            continue
        tags[start] = f"B-{slot_name}"
        for idx in range(start + 1, end):
            tags[idx] = f"I-{slot_name}"
        occupied.update(range(start, end))
    return tags


def make_single_sample(rng: random.Random) -> dict[str, Any]:
    intent = rng.choice(INTENTS)
    slots: dict[str, str] = {}

    if intent == "get_weather":
        slots["city"] = rng.choice(CITIES)
        if rng.random() < 0.6:
            slots["date"] = rng.choice(DATES)
        text = (
            f"帮我查{slots['city']}{slots['date']}天气"
            if "date" in slots
            else f"查一下{slots['city']}天气"
        )
    elif intent == "set_alarm":
        slots["time"] = rng.choice(TIMES)
        if rng.random() < 0.5:
            slots["date"] = rng.choice(DATES)
        if rng.random() < 0.4:
            slots["label"] = rng.choice(LABELS)
        text = f"帮我设个{slots['time']}的闹钟"
        if "date" in slots:
            text = f"{slots['date']}{text}"
        if "label" in slots:
            text = f"{text}，标签{slots['label']}"
    elif intent == "play_music":
        if rng.random() < 0.7:
            slots["song"] = rng.choice(SONGS)
        if rng.random() < 0.7:
            slots["artist"] = rng.choice(ARTISTS)
        if "song" in slots and "artist" in slots:
            text = f"播放{slots['artist']}的{slots['song']}"
        elif "song" in slots:
            text = f"放一首{slots['song']}"
        elif "artist" in slots:
            text = f"播放{slots['artist']}的歌"
        else:
            text = "随便放首歌"
    elif intent == "control_device":
        slots["device"] = rng.choice(DEVICES)
        slots["action"] = rng.choice(ACTIONS)
        if rng.random() < 0.6:
            slots["room"] = rng.choice(ROOMS)
        if slots["action"] in {"调高", "调低"} and rng.random() < 0.8:
            slots["value"] = rng.choice(VALUES)
        room_text = f"把{slots['room']}" if "room" in slots else "把"
        text = f"{room_text}{slots['device']}{slots['action']}"
        if "value" in slots:
            text = f"{text}到{slots['value']}"
    else:
        text = rng.choice(UNKNOWN_TEXTS)

    tokens = tokenize(text)
    bio_tags = build_bio_tags(tokens, slots)
    return {
        "text": text,
        "tokens": tokens,
        "intent": intent,
        "slots": slots,
        "bio_tags": bio_tags,
    }


def make_followup_dialogue(
    conversation_id: str, intent: str, rng: random.Random
) -> dict[str, Any]:
    """Create dialogue with missing required slots then user fills them."""
    if intent == "set_alarm":
        date = rng.choice(DATES)
        time = rng.choice(TIMES)
        turns: list[dict[str, Any]] = [
            {
                "role": "user",
                "text": "帮我设个闹钟",
                "gold_intent": intent,
                "gold_slots": {},
            },
            {"role": "assistant", "text": "好的，请问哪天几点？"},
            {
                "role": "user",
                "text": f"{date}{time}",
                "gold_intent": intent,
                "gold_slots": {"date": date, "time": time},
            },
        ]
        final_slots = {"date": date, "time": time}
    elif intent == "get_weather":
        city = rng.choice(CITIES)
        turns = [
            {
                "role": "user",
                "text": "帮我查天气",
                "gold_intent": intent,
                "gold_slots": {},
            },
            {"role": "assistant", "text": "你想查询哪个城市？"},
            {
                "role": "user",
                "text": city,
                "gold_intent": intent,
                "gold_slots": {"city": city},
            },
        ]
        final_slots = {"city": city}
    else:
        device = rng.choice(DEVICES)
        action = rng.choice(["打开", "关闭"])
        room = rng.choice(ROOMS)
        turns = [
            {
                "role": "user",
                "text": "控制一下设备",
                "gold_intent": intent,
                "gold_slots": {},
            },
            {"role": "assistant", "text": "请说设备和操作。"},
            {
                "role": "user",
                "text": f"把{room}{device}{action}",
                "gold_intent": intent,
                "gold_slots": {"device": device, "room": room, "action": action},
            },
        ]
        final_slots = {"device": device, "room": room, "action": action}

    return {
        "conversation_id": conversation_id,
        "turns": turns,
        "final_tool_call": {"intent": intent, "slots": final_slots},
    }


def make_dialogue_sample(conversation_id: str, rng: random.Random) -> dict[str, Any]:
    intent = rng.choice(
        ["get_weather", "set_alarm", "play_music", "control_device", "unknown"]
    )

    if intent in {"set_alarm", "get_weather", "control_device"} and rng.random() < 0.6:
        return make_followup_dialogue(conversation_id, intent, rng)

    if intent == "set_alarm":
        date = rng.choice(DATES)
        time = rng.choice(TIMES)
        turns = [
            {
                "role": "user",
                "text": f"{date}帮我设{time}闹钟",
                "gold_intent": intent,
                "gold_slots": {"date": date, "time": time},
            },
            {"role": "assistant", "text": "好的，已为你设置。"},
        ]
        final_slots = {"date": date, "time": time}
    elif intent == "get_weather":
        city = rng.choice(CITIES)
        turns = [
            {
                "role": "user",
                "text": f"查{city}天气",
                "gold_intent": intent,
                "gold_slots": {"city": city},
            },
            {"role": "assistant", "text": "收到，正在查询。"},
        ]
        final_slots = {"city": city}
    elif intent == "play_music":
        song = rng.choice(SONGS)
        artist = rng.choice(ARTISTS)
        turns = [
            {
                "role": "user",
                "text": f"播放{artist}的{song}",
                "gold_intent": intent,
                "gold_slots": {"artist": artist, "song": song},
            },
            {"role": "assistant", "text": "好的，马上播放。"},
        ]
        final_slots = {"artist": artist, "song": song}
    elif intent == "control_device":
        device = rng.choice(DEVICES)
        action = rng.choice(["打开", "关闭"])
        turns = [
            {
                "role": "user",
                "text": f"把{device}{action}",
                "gold_intent": intent,
                "gold_slots": {"device": device, "action": action},
            },
            {"role": "assistant", "text": "好的，已执行。"},
        ]
        final_slots = {"device": device, "action": action}
    else:
        text = rng.choice(UNKNOWN_TEXTS)
        turns = [
            {"role": "user", "text": text, "gold_intent": "unknown", "gold_slots": {}},
            {"role": "assistant", "text": "抱歉，我暂时无法处理这个请求。"},
        ]
        final_slots = {}

    return {
        "conversation_id": conversation_id,
        "turns": turns,
        "final_tool_call": {"intent": intent, "slots": final_slots},
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_single(
    samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    n = len(samples)
    n_train = int(n * 0.8)
    n_dev = int(n * 0.1)
    n_test = n - n_train - n_dev
    train = samples[:n_train]
    dev = samples[n_train : n_train + n_dev]
    test = samples[n_train + n_dev : n_train + n_dev + n_test]
    return train, dev, test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic NLU datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_single", type=int, default=300)
    parser.add_argument("--n_dialogue", type=int, default=80)
    parser.add_argument("--out_dir", type=str, default="data")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)

    single = [make_single_sample(rng) for _ in range(args.n_single)]
    train, dev, test = split_single(single)

    dialogues = [
        make_dialogue_sample(f"conv_{idx:04d}", rng) for idx in range(args.n_dialogue)
    ]
    if args.n_dialogue > 0:
        dialogues[0] = make_followup_dialogue("conv_0000", "set_alarm", rng)

    write_jsonl(out_dir / "single_train.jsonl", train)
    write_jsonl(out_dir / "single_dev.jsonl", dev)
    write_jsonl(out_dir / "single_test.jsonl", test)
    write_jsonl(out_dir / "dialogue_test.jsonl", dialogues)


if __name__ == "__main__":
    main()
