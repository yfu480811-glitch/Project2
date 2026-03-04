"""Minimal local shim for pydantic used in offline sandbox tests."""

from dataclasses import MISSING
from typing import Any, Callable


class _FieldInfo:
    def __init__(
        self,
        default: Any = MISSING,
        *,
        default_factory: Callable[[], Any] | None = None,
        ge: float | None = None,
        le: float | None = None,
    ) -> None:
        self.default = default
        self.default_factory = default_factory
        self.ge = ge
        self.le = le


class BaseModel:
    """Very small subset of pydantic BaseModel."""

    def __init__(self, **data: Any) -> None:
        annotations = getattr(self.__class__, "__annotations__", {})
        for name in annotations:
            class_value = getattr(self.__class__, name, MISSING)
            if name in data:
                value = data[name]
            elif isinstance(class_value, _FieldInfo):
                if class_value.default_factory is not None:
                    value = class_value.default_factory()
                elif class_value.default is not MISSING:
                    value = class_value.default
                else:
                    raise TypeError(f"missing required field: {name}")
            elif class_value is not MISSING:
                value = class_value
            else:
                raise TypeError(f"missing required field: {name}")
            setattr(self, name, value)

    def model_dump(self) -> dict[str, Any]:
        annotations = getattr(self.__class__, "__annotations__", {})
        return {name: getattr(self, name) for name in annotations}


def Field(
    default: Any = MISSING,
    *,
    default_factory: Callable[[], Any] | None = None,
    ge: float | None = None,
    le: float | None = None,
) -> Any:
    return _FieldInfo(default=default, default_factory=default_factory, ge=ge, le=le)


__all__ = ["BaseModel", "Field"]
