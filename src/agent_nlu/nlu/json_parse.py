"""Robust JSON extraction and validation utilities for teacher outputs."""

from __future__ import annotations

import json
import re
from typing import Any


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Extract first JSON object from arbitrary text."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fenced:
        return _safe_load(fenced.group(1))

    direct = _safe_load(text.strip())
    if direct is not None:
        return direct

    brace_match = re.search(r"\{.*\}", text, flags=re.S)
    if brace_match:
        return _safe_load(brace_match.group(0))
    return None


def _safe_load(payload: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(payload)
    except Exception:
        return None
    if isinstance(obj, dict):
        return obj
    return None


def normalize_teacher_output(
    raw: dict[str, Any] | None,
) -> tuple[str, dict[str, str], float]:
    """Validate and normalize teacher output fields."""
    if raw is None:
        return "unknown", {}, 0.01

    intent_obj = raw.get("intent", "unknown")
    intent = str(intent_obj) if isinstance(intent_obj, (str, int, float)) else "unknown"

    slots_obj = raw.get("slots", {})
    slots: dict[str, str] = {}
    if isinstance(slots_obj, dict):
        for key, value in slots_obj.items():
            if value is None:
                continue
            slots[str(key)] = str(value)

    conf_obj = raw.get("confidence", 0.01)
    try:
        confidence = float(conf_obj)
    except Exception:
        confidence = 0.01
    confidence = max(0.0, min(1.0, confidence))

    return intent, slots, confidence
