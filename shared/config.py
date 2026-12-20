"""Cross-service typed configuration backed by pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_ENV: Literal["local", "staging", "production"] = "local"
    INFERENCE_MODE: Literal["mock", "live"] = "mock"
    MOCK_STEP_DELAY_MS: int = Field(default=10, ge=0)
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    AUDIO_SAMPLE_RATE: int = Field(default=16000, gt=0)
    AUDIO_CHANNELS: int = Field(default=1, ge=1, le=2)
    AUDIO_SAMPLE_WIDTH_BYTES: int = Field(default=2, gt=0)
    AUDIO_FRAME_MS: int = Field(default=32, gt=0)
    MAX_UTTERANCE_SECONDS: int = Field(default=30, gt=0)

    MODEL_CACHE_DIR: Path = Path("/workspace/models")
    HF_HUB_OFFLINE: bool = False

    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION: str = "uk_banking_regulation"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
