"""Application configuration."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for agent_nlu."""

    model_config = SettingsConfigDict(env_prefix="AGENT_NLU_", extra="ignore")

    app_name: str = Field(default="agent_nlu")
    app_env: str = Field(default="dev")
    app_debug: bool = Field(default=False)

    nlu_backend: str = Field(default="regex")
    intent_model_name_or_path: str = Field(default="artifacts/student_intent")
    slot_model_name_or_path: str = Field(default="artifacts/student_slots")
    intent_artifact_dir: str = Field(default="artifacts/student_intent")
    slot_artifact_dir: str = Field(default="artifacts/student_slots")
    teacher_model_path: str = Field(default="")

    max_turns: int = Field(default=20, ge=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
