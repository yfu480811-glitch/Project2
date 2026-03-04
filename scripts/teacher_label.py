# ruff: noqa: E402
"""Generate teacher pseudo labels for single-turn data."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_nlu.nlu.teacher_llm import TeacherLLM


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", type=str, required=True)
    parser.add_argument("--out", dest="out_path", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(Path(args.in_path))

    teacher_model_path = os.getenv("TEACHER_MODEL_PATH", "").strip()
    teacher = TeacherLLM(teacher_model_path) if teacher_model_path else None

    out_rows: list[dict[str, Any]] = []
    for row in rows:
        text = str(row.get("text", ""))
        if teacher is None:
            teacher_intent = str(row.get("intent", "unknown"))
            teacher_slots = row.get("slots", {})
            confidence = 1.0
        else:
            labeled = teacher.label(text)
            teacher_intent = labeled.intent
            teacher_slots = labeled.slots
            confidence = labeled.confidence

        out_rows.append(
            {
                "text": text,
                "tokens": row.get("tokens", []),
                "intent": row.get("intent", "unknown"),
                "slots": row.get("slots", {}),
                "bio_tags": row.get("bio_tags", []),
                "teacher_intent": teacher_intent,
                "teacher_slots": teacher_slots,
                "teacher_confidence": confidence,
            }
        )

    write_jsonl(Path(args.out_path), out_rows)


if __name__ == "__main__":
    main()
