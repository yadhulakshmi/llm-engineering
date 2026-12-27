import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationError(ValueError):
    pass


class Settings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    GROQ_API_KEY: SecretStr = Field(default=SecretStr(""), repr=False)
    GROQ_PRIMARY_MODEL: str = "openai/gpt-oss-20b"
    GROQ_FALLBACK_MODEL: str = "openai/gpt-oss-120b"
    GROQ_COMPARISON_MODEL: str = "qwen/qwen3.8-27b"
    MAX_LIVE_REQUESTS: int = Field(0, ge=0, le=8)
    MAX_REPAIRS: int = Field(1, ge=0, le=1)
    DUPLICATE_THRESHOLD: float = Field(0.90, ge=0, le=1)
    SEMANTIC_THRESHOLD: float = Field(0.92, ge=0, le=1)
    REQUEST_TIMEOUT_SECONDS: int = Field(30, ge=1, le=120)
    MAX_RETRIES: int = Field(0, ge=0, le=1)
    MAX_BATCH_SIZE: int = Field(5, ge=1, le=50)
    MAX_CONCURRENCY: int = Field(1, ge=1, le=2)

    @field_validator("GROQ_PRIMARY_MODEL", "GROQ_FALLBACK_MODEL", "GROQ_COMPARISON_MODEL")
    @classmethod
    def model_id(cls, value):
        if not value or any(char.isspace() for char in value):
            raise ValueError("Invalid model ID")
        return value

    @classmethod
    def load(cls):
        local = dotenv_values(ROOT / ".env", interpolate=False, encoding="utf-8-sig")
        values = {name: os.environ.get(name, local.get(name)) for name in cls.model_fields}
        try:
            return cls(**{key: value for key, value in values.items() if value is not None})
        except ValidationError:
            raise ConfigurationError("Invalid project settings. Check model IDs and numeric limits.") from None
