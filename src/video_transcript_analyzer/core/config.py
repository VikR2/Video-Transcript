"""Configuration management for Video Transcript Analyzer."""

import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    openai_api_key: str = Field(default="", description="OpenAI API key")
    anthropic_api_key: str = Field(default="", description="Anthropic API key")

    # Whisper settings
    whisper_model: Literal["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"] = (
        Field(default="base", description="Whisper model size")
    )
    use_local_whisper: bool = Field(
        default=True, description="Use local Whisper model instead of API"
    )

    # Analysis provider
    analysis_provider: Literal["openai", "anthropic"] = Field(
        default="openai", description="LLM provider for analysis"
    )

    # Output settings
    output_dir: Path = Field(default=Path("./output"), description="Output directory for results")

    # Video processing settings
    max_video_duration: int = Field(
        default=0, description="Maximum video duration in seconds (0 = unlimited)"
    )
    chunk_size: int = Field(
        default=600, description="Chunk size for long videos in seconds (10 min default)"
    )

    # Audio settings
    audio_sample_rate: int = Field(default=16000, description="Audio sample rate for processing")

    def ensure_output_dir(self) -> Path:
        """Ensure output directory exists and return it."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir

    @property
    def has_openai_key(self) -> bool:
        """Check if OpenAI API key is configured."""
        return bool(self.openai_api_key)

    @property
    def has_anthropic_key(self) -> bool:
        """Check if Anthropic API key is configured."""
        return bool(self.anthropic_api_key)


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()
