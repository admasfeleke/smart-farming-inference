from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    host: str = "127.0.0.1"
    port: int = 9010
    inference_token: str = ""
    model_manifest: str = "config/models.json"
    model_version: str = "smart-farming-inference-v1"
    pixel_scale: str = "0_1"
    image_size: int = 224
    confidence_high_threshold: float = 0.85
    confidence_reject_threshold: float = 0.35

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="INFERENCE_",
        extra="ignore",
    )

    @property
    def manifest_path(self) -> Path:
        return Path(self.model_manifest)


@lru_cache
def get_settings() -> Settings:
    return Settings()
