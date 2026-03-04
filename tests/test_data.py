"""Tests for synthetic data generation pipeline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REQUIRED_SLOTS: dict[str, set[str]] = {
    "get_weather": {"city"},
    "set_alarm": {"time"},
    "play_music": set(),
    "control_device": {"device", "action"},
    "unknown": set(),
}


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def test_generate_data(tmp_path: Path) -> None:
    out_dir = tmp_path / "data"
    subprocess.run(
        [
            "python",
            "scripts/generate_data.py",
            "--seed",
            "42",
            "--n_single",
            "50",
            "--n_dialogue",
            "20",
            "--out_dir",
            str(out_dir),
        ],
        check=True,
    )

    train = _read_jsonl(out_dir / "single_train.jsonl")
    dev = _read_jsonl(out_dir / "single_dev.jsonl")
    test = _read_jsonl(out_dir / "single_test.jsonl")
    dialogues = _read_jsonl(out_dir / "dialogue_test.jsonl")

    assert len(train) == 40
    assert len(dev) == 5
    assert len(test) == 5
    assert len(dialogues) == 20

    all_single = train + dev + test
    for sample in all_single:
        tokens = sample["tokens"]
        bio_tags = sample["bio_tags"]
        assert isinstance(tokens, list)
        assert isinstance(bio_tags, list)
        assert len(tokens) == len(bio_tags)

        intent = str(sample["intent"])
        slots = sample["slots"]
        assert isinstance(slots, dict)
        required = REQUIRED_SLOTS[intent]
        assert required.issubset(set(slots.keys()))

    has_followup = False
    for dialogue in dialogues:
        turns = dialogue["turns"]
        final_tool_call = dialogue["final_tool_call"]
        assert isinstance(turns, list)
        assert isinstance(final_tool_call, dict)
        intent = str(final_tool_call["intent"])
        slots = final_tool_call["slots"]
        assert isinstance(slots, dict)
        required = REQUIRED_SLOTS[intent]
        assert required.issubset(set(slots.keys()))

        user_turns = [
            turn
            for turn in turns
            if isinstance(turn, dict) and turn.get("role") == "user"
        ]
        if len(user_turns) >= 2:
            first_slots = user_turns[0].get("gold_slots")
            last_slots = user_turns[-1].get("gold_slots")
            if isinstance(first_slots, dict) and isinstance(last_slots, dict):
                if len(first_slots) < len(last_slots):
                    has_followup = True

    assert has_followup
