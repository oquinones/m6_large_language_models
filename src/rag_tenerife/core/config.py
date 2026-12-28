"""Configuración de la aplicación mediante el entorno y el archivo ``.env``."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    SecretStr,
    StringConstraints,
    ValidationInfo,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_tenerife.core import paths


class Settings(BaseSettings):
    """Configuración validada de la aplicación.

    Cada campo corresponde a la variable de entorno del mismo nombre en
    mayúsculas. Las variables vacías se consideran no definidas.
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

    # Parámetros del modelo de lenguaje
    llm_temperature: float = Field(default=0.2, ge=0, le=2)
    llm_top_p: float = Field(default=0.8, ge=0, le=1)
    llm_max_tokens: int = Field(default=800, gt=0)

    # Conversación
    history_max_tokens: int = Field(default=2000, ge=0)

    # Herramientas y llamadas a funciones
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

    # Ingesta
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0, validate_default=True)

    # Si se omite la URL, Qdrant utiliza el directorio local ``qdrant_dir``.
    qdrant_url: str | None = None
    qdrant_collection: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1)
    ] = "tenerife_guide"

    # Recuperación
    retrieval_top_k: int = Field(default=5, ge=1)

    # Rutas
    pdf_path: Path = paths.PDF_PATH
    processed_dir: Path = paths.PROCESSED_DIR
    qdrant_dir: Path = paths.QDRANT_DIR
    logs_dir: Path = paths.LOGS_DIR
    excluded_images_path: Path = paths.EXCLUDED_IMAGES_PATH

    # Registro de eventos
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = (
        "INFO"
    )

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value: Any) -> Any:
        """Elimina espacios y saltos de línea en los extremos de la clave."""
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("api_url", "qdrant_url", mode="before")
    @classmethod
    def _blank_as_none(cls, value: Any) -> Any:
        """Sustituye por ``None`` los valores opcionales en blanco."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: Any) -> Any:
        """Admite el nivel de registro en mayúsculas o minúsculas."""
        if isinstance(value, str):
            return value.upper()
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_below_size(cls, value: int, info: ValidationInfo) -> int:
        """Exige un solapamiento menor que el tamaño del fragmento."""
        size = info.data.get("chunk_size")
        if size is not None and value >= size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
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
        """Resuelve las rutas relativas desde la raíz del proyecto."""
        return paths.resolve_path(value)


@lru_cache
def get_settings() -> Settings:
    """Devuelve la configuración, cargada una sola vez por proceso."""
    return Settings()
