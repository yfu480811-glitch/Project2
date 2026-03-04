# ruff: noqa: E402
"""Optional dynamic quantization for intent model."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_dir", type=str, required=True)
    p.add_argument("--out", dest="out_dir", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        transformers = importlib.import_module("transformers")
        torch = importlib.import_module("torch")
    except Exception:
        print("transformers/torch unavailable, skip quantization")
        return

    model = transformers.AutoModelForSequenceClassification.from_pretrained(args.in_dir)
    qmodel = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qmodel.save_pretrained(str(out_dir))
    tok = transformers.AutoTokenizer.from_pretrained(args.in_dir)
    tok.save_pretrained(str(out_dir))
    print(f"quantized model saved to {out_dir}")


if __name__ == "__main__":
    main()
