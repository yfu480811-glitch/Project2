# ruff: noqa: E402
"""Offline evaluation for single-turn NLU."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import argparse
import json
from collections import Counter
from typing import Any

from agent_nlu.nlu.regex_nlu import RegexNLU
from agent_nlu.nlu.student import StudentNLU


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def spans_from_bio(
    tokens: list[str], tags: list[str]
) -> set[tuple[str, int, int, str]]:
    spans: set[tuple[str, int, int, str]] = set()
    i = 0
    while i < len(tags):
        tag = tags[i]
        if tag.startswith("B-"):
            slot = tag[2:]
            start = i
            i += 1
            while i < len(tags) and tags[i] == f"I-{slot}":
                i += 1
            end = i
            value = "".join(tokens[start:end])
            spans.add((slot, start, end, value))
        else:
            i += 1
    return spans


def build_nlu(backend: str, intent_model: str, slot_model: str) -> Any:
    if backend == "regex":
        return RegexNLU()
    if backend == "student":
        return StudentNLU(
            intent_model_name_or_path=intent_model,
            slot_model_name_or_path=slot_model,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate NLU on single-turn data")
    parser.add_argument("--data", type=str, default="data/single_test.jsonl")
    parser.add_argument(
        "--backend", type=str, choices=["regex", "student"], default="regex"
    )
    parser.add_argument("--intent-model", type=str, default="artifacts/student_intent")
    parser.add_argument("--slot-model", type=str, default="artifacts/student_slots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = read_jsonl(Path(args.data))
    nlu = build_nlu(args.backend, args.intent_model, args.slot_model)

    intent_correct = 0
    total = len(data)

    tp = 0
    fp = 0
    fn = 0
    confusion_counter: Counter[tuple[str, str]] = Counter()
    confusion_samples: list[tuple[str, str, str]] = []

    for row in data:
        text = str(row["text"])
        gold_intent = str(row["intent"])
        gold_tokens = [str(t) for t in row["tokens"]]
        gold_tags = [str(t) for t in row["bio_tags"]]

        pred = nlu.predict(text)

        if pred.intent == gold_intent:
            intent_correct += 1
        else:
            confusion_counter[(gold_intent, pred.intent)] += 1
            confusion_samples.append((gold_intent, pred.intent, text))

        pred_tokens = pred.tokens if pred.tokens is not None else gold_tokens
        pred_tags = (
            pred.bio_tags if pred.bio_tags is not None else ["O"] * len(pred_tokens)
        )

        gold_spans = spans_from_bio(gold_tokens, gold_tags)
        pred_spans = spans_from_bio(pred_tokens, pred_tags)

        tp += len(gold_spans & pred_spans)
        fp += len(pred_spans - gold_spans)
        fn += len(gold_spans - pred_spans)

    intent_acc = intent_correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    print(f"backend={args.backend}")
    print(f"samples={total}")
    print(f"intent_accuracy={intent_acc:.4f}")
    print(f"slot_span_micro_f1={f1:.4f} (p={precision:.4f}, r={recall:.4f})")
    print("top_confusions:")

    for (gold, pred), cnt in confusion_counter.most_common(10):
        print(f"  {gold} -> {pred}: {cnt}")

    print("confusion_examples:")
    for gold, pred, text in confusion_samples[:10]:
        print(f"  gold={gold} pred={pred} text={text}")


if __name__ == "__main__":
    main()
