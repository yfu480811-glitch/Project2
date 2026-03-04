# ruff: noqa: E402
"""Train student intent model (transformers Trainer, with offline fallback)."""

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


def _fallback_train(
    train_rows: list[dict[str, Any]], out_dir: Path, label_source: str
) -> None:
    keywords: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in train_rows:
        text = str(row.get("text", ""))
        intent = (
            str(row.get("teacher_intent", "unknown"))
            if label_source == "teacher"
            else str(row.get("intent", "unknown"))
        )
        for ch in text:
            if ch.strip():
                keywords[intent][ch] += 1

    model = {
        "type": "simple_intent",
        "labels": list(keywords.keys()),
        "keywords": {k: dict(v) for k, v in keywords.items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "simple_intent.json").write_text(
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
        torch = importlib.import_module("torch")
    except Exception:
        _fallback_train(train_rows, out_dir, args.label_source)
        return

    labels = sorted(
        {
            str(
                row.get(
                    "teacher_intent" if args.label_source == "teacher" else "intent"
                )
            )
            for row in train_rows
        }
    )
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_name)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
    )

    def convert(rows: list[dict[str, Any]]) -> Any:
        texts = [str(r["text"]) for r in rows]
        ys = [
            label2id[
                str(r["teacher_intent" if args.label_source == "teacher" else "intent"])
            ]
            for r in rows
        ]
        ds = datasets.Dataset.from_dict({"text": texts, "labels": ys})

        def tok(batch: dict[str, Any]) -> dict[str, Any]:
            return tokenizer(batch["text"], truncation=True)

        return ds.map(tok, batched=True)

    train_ds = convert(train_rows)

    training_args = transformers.TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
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

    with torch.no_grad():
        trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))


if __name__ == "__main__":
    main()
