# ruff: noqa: E402
"""Benchmark latency across NLU backends."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_nlu.nlu.regex_nlu import RegexNLU
from agent_nlu.nlu.student import StudentNLU
from agent_nlu.nlu.teacher_llm import TeacherLLM


def read_texts(path: Path, n: int) -> list[str]:
    rows: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            rows.append(str(json.loads(line).get("text", "")))
    return rows


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    idx = int((len(values) - 1) * p)
    return sorted(values)[idx]


def bench(name: str, fn: Any, texts: list[str]) -> dict[str, float]:
    latencies: list[float] = []
    for text in texts:
        t0 = time.perf_counter()
        fn(text)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return {
        "avg_ms": statistics.mean(latencies) if latencies else 0.0,
        "p50_ms": percentile(latencies, 0.5),
        "p95_ms": percentile(latencies, 0.95),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/single_test.jsonl")
    p.add_argument("--backend", type=str, default="regex,student,teacher")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--intent-model", type=str, default="artifacts/student_intent")
    p.add_argument("--slot-model", type=str, default="artifacts/student_slots")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    texts = read_texts(Path(args.data), args.n)
    backends = [b.strip() for b in args.backend.split(",") if b.strip()]

    results: dict[str, dict[str, float]] = {}
    if "regex" in backends:
        nlu = RegexNLU()
        results["regex"] = bench("regex", lambda t: nlu.predict(t), texts)

    if "student" in backends:
        nlu = StudentNLU(args.intent_model, args.slot_model)
        results["student"] = bench("student", lambda t: nlu.predict(t), texts)

    if "teacher" in backends:
        path = os.getenv("TEACHER_MODEL_PATH", "").strip()
        if path:
            teacher = TeacherLLM(path)
            results["teacher"] = bench("teacher", lambda t: teacher.label(t), texts)

    print("| backend | avg_ms | p50_ms | p95_ms |")
    print("|---|---:|---:|---:|")
    for name, m in results.items():
        print(f"| {name} | {m['avg_ms']:.2f} | {m['p50_ms']:.2f} | {m['p95_ms']:.2f} |")


if __name__ == "__main__":
    main()
