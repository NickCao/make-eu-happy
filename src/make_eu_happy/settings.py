from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "make-eu-happy"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    upstream_base_url: str = "https://api.openai.com"
    host: str = "0.0.0.0"
    port: int = 4000
    log_level: str = "info"
    request_timeout: float = 600.0
    connect_timeout: float = 15.0

    videoseal_model: str = "videoseal_1.0"
    videoseal_checkpoint_url: str = "https://dl.fbaipublicfiles.com/videoseal/y_256b_img.pth"
    videoseal_checkpoint_path: Path | None = None
    videoseal_message: str = "make-eu-happy"
    device: str = "cpu"
    cache_dir: Path = _default_cache_dir()

    audioseal_model: str = "audioseal_wm_16bits"
    audioseal_generator_path: Path | None = None
    audioseal_message: str = "make-eu-happy"
    audio_pcm_sample_rate: int = 24000

    image_quality: int = 95
    video_crf: int = 23
    video_preset: str = "veryfast"
    video_chunk_size: int = 32

    max_media_bytes: int = 512 * 1024 * 1024
    fail_closed: bool = True
    fetch_remote_images: bool = True
    remote_fetch_timeout: float = 30.0

    @property
    def videoseal_bits(self) -> list[int]:
        """Deterministic payload derived from the configured label."""
        return self.payload_bits(self.videoseal_message, 256)

    @property
    def audioseal_bits(self) -> list[int]:
        return self.payload_bits(self.audioseal_message, 16)

    @staticmethod
    def payload_bits(message: str, nbits: int) -> list[int]:
        digest = hashlib.sha256(message.encode("utf-8")).digest()
        bits = [(byte >> (7 - bit)) & 1 for byte in digest for bit in range(8)]
        return (bits * ((nbits + 255) // 256))[:nbits]


@lru_cache
def get_settings() -> Settings:
    return Settings()
