"""NLU base interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agent_nlu.schema import NLUResult


class BaseNLU(ABC):
    """Abstract NLU interface."""

    @abstractmethod
    def predict(self, text: str, context: list[str] | None = None) -> NLUResult:
        """Predict intent and slots from one user utterance."""
        raise NotImplementedError
