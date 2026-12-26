"""Application settings read from the environment and the ``.env`` file."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_tenerife.core import paths


class Settings(BaseSettings):
    """Validated application settings.

    Each field maps to the environment variable with the same name in
    upper case. Empty variables are treated as not set.
    """

    model_config = SettingsConfigDict(
        env_file=paths.ENV_FILE,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    # OpenAI
    openai_api_key: SecretStr | None = None
    llm_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"

    # Language model parameters
    llm_temperature: float = Field(default=0.2, ge=0, le=2)
    llm_top_p: float = Field(default=0.8, ge=0, le=1)
    llm_max_tokens: int = Field(default=800, gt=0)

    # Tools (function calling)
    weather_api_url: str = "https://api.open-meteo.com/v1/forecast"
    weather_timeout_s: float = Field(default=5, gt=0)
    weather_max_retries: int = Field(default=2, ge=0)
    weather_retry_backoff_s: float = Field(default=0.5, ge=0)
    weather_max_forecast_days: int = Field(default=15, ge=0, le=15)
    tool_max_rounds: int = Field(default=3, ge=1)

    # FastAPI
    api_url: str | None = None
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_timeout_s: float = Field(default=120, gt=0)
    api_ingest_enabled: bool = False

    # Vector store: without a URL, Qdrant runs locally in ``qdrant_dir``.
    qdrant_url: str | None = None

    # Paths
    pdf_path: Path = paths.PDF_PATH
    processed_dir: Path = paths.PROCESSED_DIR
    qdrant_dir: Path = paths.QDRANT_DIR
    logs_dir: Path = paths.LOGS_DIR
    excluded_images_path: Path = paths.EXCLUDED_IMAGES_PATH

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = (
        "INFO"
    )

    @field_validator("openai_api_key", "api_url", "qdrant_url", mode="before")
    @classmethod
    def _blank_as_none(cls, value: Any) -> Any:
        """Turn blank optional values into ``None``."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: Any) -> Any:
        """Accept the log level in any letter case."""
        if isinstance(value, str):
            return value.upper()
        return value

    @field_validator(
        "pdf_path",
        "processed_dir",
        "qdrant_dir",
        "logs_dir",
        "excluded_images_path",
    )
    @classmethod
    def _anchor_to_root(cls, value: Path) -> Path:
        """Resolve relative paths against the project root."""
        return paths.resolve_path(value)


@lru_cache
def get_settings() -> Settings:
    """Return the settings, loaded once per process."""
    return Settings()
