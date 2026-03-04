"""Minimal local shim for pydantic-settings."""

from typing import Any

from pydantic import BaseModel

SettingsConfigDict = dict[str, Any]


class BaseSettings(BaseModel):
    """Placeholder BaseSettings."""

    pass


__all__ = ["BaseSettings", "SettingsConfigDict"]
