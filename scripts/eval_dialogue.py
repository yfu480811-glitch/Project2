# ruff: noqa: E402
"""Evaluate end-to-end dialogue tool-call success on dialogue_test.jsonl."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import argparse
import json
from typing import Any

from agent_nlu.config import Settings
from agent_nlu.dialogue.manager import DialogueManager
from agent_nlu.dialogue.policy import REQUIRED_SLOTS


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _required_slots_match(
    intent: str, pred_slots: dict[str, Any], gold_slots: dict[str, Any]
) -> bool:
    required = REQUIRED_SLOTS.get(intent, [])
    for slot in required:
        if str(pred_slots.get(slot, "")) != str(gold_slots.get(slot, "")):
            return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate dialogue tool-call success")
    parser.add_argument("--data", type=str, default="data/dialogue_test.jsonl")
    parser.add_argument(
        "--backend", type=str, choices=["regex", "student"], default="regex"
    )
    parser.add_argument("--intent-model", type=str, default="artifacts/student_intent")
    parser.add_argument("--slot-model", type=str, default="artifacts/student_slots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings(
        nlu_backend=args.backend,
        intent_model_name_or_path=args.intent_model,
        slot_model_name_or_path=args.slot_model,
    )
    manager = DialogueManager.from_settings(settings)

    dialogues = read_jsonl(Path(args.data))
    success = 0
    success_turns = 0
    failures: list[str] = []

    for sample in dialogues:
        conv_id = str(sample["conversation_id"])
        turns = sample["turns"]
        final = sample["final_tool_call"]
        gold_intent = str(final["intent"])
        gold_slots = final["slots"] if isinstance(final["slots"], dict) else {}

        final_call = None
        final_turn_index = 0
        user_turn_count = 0
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            if turn.get("role") != "user":
                continue
            user_turn_count += 1
            text = str(turn.get("text", ""))
            _assistant_text, tool_call = manager.handle(conv_id, text)
            if tool_call is not None:
                final_call = tool_call
                final_turn_index = user_turn_count

        if final_call is None:
            failures.append(f"{conv_id}: no tool call, gold={gold_intent}/{gold_slots}")
            continue

        pred_intent = final_call.tool_name
        pred_slots = final_call.arguments

        ok = pred_intent == gold_intent and _required_slots_match(
            gold_intent, pred_slots, gold_slots
        )
        if ok:
            success += 1
            success_turns += final_turn_index
        else:
            failures.append(
                f"{conv_id}: pred={pred_intent}/{pred_slots} gold={gold_intent}/{gold_slots}"
            )

    total = len(dialogues)
    success_rate = success / total if total else 0.0
    avg_turns_to_success = success_turns / success if success else 0.0

    print(f"backend={args.backend}")
    print(f"dialogues={total}")
    print(f"tool_call_success_rate={success_rate:.4f}")
    print(f"avg_turns_to_success={avg_turns_to_success:.2f}")
    print("failed_cases_top10:")
    for item in failures[:10]:
        print(f"  {item}")


if __name__ == "__main__":
    main()
