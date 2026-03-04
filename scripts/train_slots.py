# ruff: noqa: E402
"""Train student slot BIO model (transformers Trainer, with offline fallback)."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=str, required=True)
    p.add_argument("--dev", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--model_name", type=str, default="bert-base-chinese")
    p.add_argument("--label_source", choices=["gold", "teacher"], default="gold")
    return p.parse_args()


def _build_bio_tags(tokens: list[str], slots: dict[str, str]) -> list[str]:
    tags = ["O"] * len(tokens)
    text = "".join(tokens)
    for slot, value in slots.items():
        start = text.find(value)
        if start < 0:
            continue
        tags[start] = f"B-{slot}"
        for i in range(start + 1, start + len(value)):
            if i < len(tags):
                tags[i] = f"I-{slot}"
    return tags


def _fallback_train(
    train_rows: list[dict[str, Any]], out_dir: Path, label_source: str
) -> None:
    gazetteer: dict[str, set[str]] = defaultdict(set)
    for row in train_rows:
        slots = (
            row.get("teacher_slots", {})
            if label_source == "teacher"
            else row.get("slots", {})
        )
        if not isinstance(slots, dict):
            continue
        for slot, value in slots.items():
            gazetteer[str(slot)].add(str(value))

    model = {
        "type": "simple_slots",
        "gazetteer": {k: sorted(v) for k, v in gazetteer.items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "simple_slots.json").write_text(
        json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    train_rows = read_jsonl(Path(args.train))
    _dev_rows = read_jsonl(Path(args.dev))
    out_dir = Path(args.out)

    try:
        datasets = importlib.import_module("datasets")
        transformers = importlib.import_module("transformers")
    except Exception:
        _fallback_train(train_rows, out_dir, args.label_source)
        return

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_name)

    all_tags = {"O"}
    for row in train_rows:
        tags = row.get("bio_tags")
        if args.label_source == "teacher":
            slots = row.get("teacher_slots", {})
            tokens = [str(t) for t in row.get("tokens", [])]
            if isinstance(slots, dict):
                tags = _build_bio_tags(
                    tokens, {str(k): str(v) for k, v in slots.items()}
                )
        if isinstance(tags, list):
            all_tags.update(str(t) for t in tags)
    label_list = sorted(all_tags)
    label2id = {t: i for i, t in enumerate(label_list)}
    id2label = {i: t for t, i in label2id.items()}

    model = transformers.AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_list),
        label2id=label2id,
        id2label=id2label,
    )

    def convert(rows: list[dict[str, Any]]) -> Any:
        texts = [str(r["text"]) for r in rows]
        labels: list[list[int]] = []
        for r in rows:
            tokens = [str(t) for t in r.get("tokens", [])]
            tags = r.get("bio_tags")
            if args.label_source == "teacher":
                slots = r.get("teacher_slots", {})
                if isinstance(slots, dict):
                    tags = _build_bio_tags(
                        tokens, {str(k): str(v) for k, v in slots.items()}
                    )
            if not isinstance(tags, list):
                tags = ["O"] * len(tokens)
            labels.append([label2id.get(str(t), label2id["O"]) for t in tags])

        ds = datasets.Dataset.from_dict({"text": texts, "slot_labels": labels})

        def tok(batch: dict[str, Any]) -> dict[str, Any]:
            enc = tokenizer(batch["text"], truncation=True)
            enc["labels"] = [
                seq[: len(enc["input_ids"][idx])]
                + [-100] * max(0, len(enc["input_ids"][idx]) - len(seq))
                for idx, seq in enumerate(batch["slot_labels"])
            ]
            return enc

        return ds.map(tok, batched=True)

    train_ds = convert(train_rows)
    training_args = transformers.TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
    )
    trainer = transformers.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))


if __name__ == "__main__":
    main()
