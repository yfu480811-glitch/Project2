"""Student NLU inference backed by HuggingFace models or lightweight local artifacts."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

from agent_nlu.nlu.base import BaseNLU
from agent_nlu.schema import NLUResult

INTENT_LABELS = [
    "get_weather",
    "set_alarm",
    "play_music",
    "control_device",
    "unknown",
]


class StudentNLU(BaseNLU):
    """Student NLU: intent classification + token classification (BIO)."""

    def __init__(
        self,
        intent_model_name_or_path: str = "artifacts/student_intent",
        slot_model_name_or_path: str = "artifacts/student_slots",
    ) -> None:
        self.intent_model_name_or_path = intent_model_name_or_path
        self.slot_model_name_or_path = slot_model_name_or_path
        self.mode = "hf"

        simple_intent_path = Path(intent_model_name_or_path) / "simple_intent.json"
        simple_slots_path = Path(slot_model_name_or_path) / "simple_slots.json"
        if simple_intent_path.exists() and simple_slots_path.exists():
            self.mode = "simple"
            self.simple_intent = json.loads(
                simple_intent_path.read_text(encoding="utf-8")
            )
            self.simple_slots = json.loads(
                simple_slots_path.read_text(encoding="utf-8")
            )
            return

        try:
            transformers = importlib.import_module("transformers")
        except Exception:
            self.mode = "simple_fallback"
            self.simple_intent = {"labels": INTENT_LABELS, "keywords": {}}
            self.simple_slots = {"gazetteer": {}}
            return

        auto_tokenizer = getattr(transformers, "AutoTokenizer")
        auto_seq = getattr(transformers, "AutoModelForSequenceClassification")
        auto_tok = getattr(transformers, "AutoModelForTokenClassification")

        self.intent_tokenizer = auto_tokenizer.from_pretrained(
            intent_model_name_or_path
        )
        self.intent_model = auto_seq.from_pretrained(intent_model_name_or_path)

        self.slot_tokenizer = auto_tokenizer.from_pretrained(slot_model_name_or_path)
        self.slot_model = auto_tok.from_pretrained(slot_model_name_or_path)

    def predict(self, text: str, context: list[str] | None = None) -> NLUResult:
        _ = context
        if self.mode.startswith("simple"):
            intent, confidence = self._predict_intent_simple(text)
            tokens = [ch for ch in text if not ch.isspace()]
            bio_tags = self._predict_slots_simple(tokens)
            slots = self._normalize_slots(self._bio_to_spans(tokens, bio_tags))
            return NLUResult(
                text=text,
                intent=intent,
                confidence=confidence,
                slots=slots,
                tokens=tokens,
                bio_tags=bio_tags,
            )

        intent, confidence = self._predict_intent(text)
        tokens, bio_tags = self._predict_slots_bio(text)
        spans = self._bio_to_spans(tokens, bio_tags)
        slots = self._normalize_slots(spans)
        return NLUResult(
            text=text,
            intent=intent,
            confidence=confidence,
            slots=slots,
            tokens=tokens,
            bio_tags=bio_tags,
        )

    def _predict_intent_simple(self, text: str) -> tuple[str, float]:
        keywords = self.simple_intent.get("keywords", {})
        if not isinstance(keywords, dict) or not keywords:
            from agent_nlu.nlu.regex_nlu import RegexNLU

            result = RegexNLU().predict(text)
            return result.intent, result.confidence

        scores: dict[str, int] = {}
        for intent, kw in keywords.items():
            if not isinstance(kw, dict):
                continue
            score = 0
            for token, cnt in kw.items():
                if token in text:
                    score += int(cnt)
            scores[str(intent)] = score

        if not scores:
            return "unknown", 0.2
        pred = max(scores, key=lambda name: scores.get(name, 0))
        total = sum(max(v, 0) for v in scores.values())
        conf = (scores[pred] / total) if total else 0.2
        return pred if pred else "unknown", float(max(0.0, min(1.0, conf)))

    def _predict_slots_simple(self, tokens: list[str]) -> list[str]:
        tags = ["O"] * len(tokens)
        text = "".join(tokens)
        gazetteer = self.simple_slots.get("gazetteer", {})
        if not isinstance(gazetteer, dict):
            return tags

        for slot, values in gazetteer.items():
            if not isinstance(values, list):
                continue
            for value in values:
                v = str(value)
                start = text.find(v)
                if start < 0:
                    continue
                tags[start] = f"B-{slot}"
                for idx in range(start + 1, start + len(v)):
                    if idx < len(tags):
                        tags[idx] = f"I-{slot}"
                break
        return tags

    def _predict_intent(self, text: str) -> tuple[str, float]:
        torch = importlib.import_module("torch")

        inputs = self.intent_tokenizer(text, return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = self.intent_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            pred_id = int(torch.argmax(probs).item())
            confidence = float(probs[pred_id].item())

        id2label = getattr(self.intent_model.config, "id2label", {})
        label = id2label.get(pred_id)
        if isinstance(label, str):
            mapped = label.lower()
            if mapped in INTENT_LABELS:
                return mapped, confidence
        if pred_id < len(INTENT_LABELS):
            return INTENT_LABELS[pred_id], confidence
        return "unknown", confidence

    def _predict_slots_bio(self, text: str) -> tuple[list[str], list[str]]:
        torch = importlib.import_module("torch")

        encoded = self.slot_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            logits = self.slot_model(**encoded).logits[0]
            pred_ids = torch.argmax(logits, dim=-1).tolist()

        id2label = getattr(self.slot_model.config, "id2label", {})
        labels = [id2label.get(int(i), "O") for i in pred_ids]

        tokens: list[str] = []
        tags: list[str] = []
        for idx, (start, end) in enumerate(offsets):
            if end <= start:
                continue
            token_text = text[start:end]
            if token_text.isspace():
                continue
            label = str(labels[idx])
            if label.startswith("LABEL_"):
                label = "O"
            tokens.append(token_text)
            tags.append(label)
        return tokens, tags

    def _bio_to_spans(self, tokens: list[str], tags: list[str]) -> dict[str, str]:
        spans: dict[str, str] = {}
        current_slot: str | None = None
        current_tokens: list[str] = []

        def flush() -> None:
            nonlocal current_slot, current_tokens
            if current_slot and current_tokens:
                spans[current_slot] = "".join(current_tokens)
            current_slot = None
            current_tokens = []

        for token, tag in zip(tokens, tags):
            if tag == "O":
                flush()
                continue
            if tag.startswith("B-"):
                flush()
                current_slot = tag[2:]
                current_tokens = [token]
            elif tag.startswith("I-") and current_slot == tag[2:]:
                current_tokens.append(token)
            else:
                flush()
        flush()
        return spans

    def _normalize_slots(self, slots: dict[str, str]) -> dict[str, str]:
        normalized = dict(slots)
        if "time" in normalized:
            normalized["time"] = normalize_time(normalized["time"])
        if "date" in normalized:
            normalized["date"] = normalized["date"]
        return normalized


def normalize_time(raw: str) -> str:
    """Normalize Chinese time text to HH:MM where possible."""
    text = raw.strip().replace("：", ":")
    hm_match = re.search(r"^(\d{1,2}):(\d{2})$", text)
    if hm_match:
        hour = int(hm_match.group(1))
        minute = int(hm_match.group(2))
        return f"{hour:02d}:{minute:02d}"

    zh_match = re.search(r"(早上|上午|晚上|下午)?(\d{1,2})点(半)?", text)
    if zh_match:
        period = zh_match.group(1) or ""
        hour = int(zh_match.group(2))
        minute = 30 if zh_match.group(3) else 0
        if period in {"晚上", "下午"} and hour < 12:
            hour += 12
        return f"{hour:02d}:{minute:02d}"

    return text
