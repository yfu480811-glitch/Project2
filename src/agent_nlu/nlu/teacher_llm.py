"""Teacher pseudo-labeling using a local causal LLM."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

from agent_nlu.nlu.json_parse import extract_first_json_object, normalize_teacher_output

PROMPT_TEMPLATE = """
你是中文 NLU 标注器。只输出 JSON，不要输出任何额外文字。

任务：给定用户文本，提取 intent 与 slots。
可选 intent：get_weather, set_alarm, play_music, control_device, unknown
输出格式必须严格为：
{"intent":"...", "slots": {"key":"value"}, "confidence": 0.0}

用户文本：{text}
""".strip()


@dataclass
class TeacherOutput:
    intent: str
    slots: dict[str, str]
    confidence: float


class TeacherLLM:
    """Wrapper around AutoModelForCausalLM for pseudo-label generation."""

    def __init__(self, model_path: str) -> None:
        if not model_path:
            raise ValueError("model_path must not be empty")
        self.model_path = model_path

        transformers = importlib.import_module("transformers")
        self.torch = importlib.import_module("torch")

        auto_tokenizer = getattr(transformers, "AutoTokenizer")
        auto_causal = getattr(transformers, "AutoModelForCausalLM")
        self.tokenizer = auto_tokenizer.from_pretrained(model_path)
        self.model = auto_causal.from_pretrained(model_path)

    def label(self, text: str) -> TeacherOutput:
        for _attempt in range(2):
            generated = self._generate(text)
            parsed = extract_first_json_object(generated)
            intent, slots, confidence = normalize_teacher_output(parsed)
            if intent != "unknown" or slots:
                return TeacherOutput(intent=intent, slots=slots, confidence=confidence)
        return TeacherOutput(intent="unknown", slots={}, confidence=0.01)

    def _generate(self, text: str) -> str:
        prompt = PROMPT_TEMPLATE.format(text=text)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(
                **encoded,
                max_new_tokens=128,
                do_sample=False,
                temperature=0.0,
            )
        return str(self.tokenizer.decode(out[0], skip_special_tokens=True))
