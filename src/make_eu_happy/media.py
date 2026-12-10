from __future__ import annotations

import base64
import binascii
import logging
from typing import Any

import httpx
from starlette.concurrency import run_in_threadpool

from .audio import AudioSealWatermarker, get_audio_watermarker
from .settings import Settings, get_settings
from .watermark import VideoSealWatermarker, get_watermarker, sniff_media

logger = logging.getLogger(__name__)


class WatermarkError(RuntimeError):
    pass


def decode_b64_image(value: str) -> bytes:
    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    value = "".join(value.split())
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise WatermarkError("Response contained invalid base64 image data") from exc


class MediaProcessor:
    """Transforms OpenAI image JSON and video/image response bytes."""

    def __init__(
        self,
        watermarker: VideoSealWatermarker | None = None,
        audio_watermarker: AudioSealWatermarker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._watermarker = watermarker
        self._audio_watermarker = audio_watermarker
        self.settings = settings or get_settings()

    @property
    def watermarker(self) -> VideoSealWatermarker:
        if self._watermarker is None:
            self._watermarker = get_watermarker()
        return self._watermarker

    async def process_image_payload(
        self, payload: dict[str, Any], client: httpx.AsyncClient
    ) -> tuple[dict[str, Any], bool]:
        entries = payload.get("data")
        if not isinstance(entries, list):
            return payload, False

        changed = False
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            raw: bytes | None = None
            if entry.get("b64_json"):
                raw = decode_b64_image(entry["b64_json"])
            elif isinstance(entry.get("url"), str) and self.settings.fetch_remote_images:
                raw = await self._fetch_remote(client, entry["url"])

            if raw is None:
                continue
            watermarked = await self._run(self.watermarker.watermark_image, raw)
            entry["b64_json"] = base64.b64encode(watermarked).decode("ascii")
            entry["url"] = None
            changed = True

        return payload, changed

    async def process_media_bytes(
        self, data: bytes, client: httpx.AsyncClient
    ) -> tuple[bytes, str | None]:
        if len(data) > self.settings.max_media_bytes:
            raise WatermarkError(
                f"Media is {len(data)} bytes, over the {self.settings.max_media_bytes} byte limit"
            )

        kind = sniff_media(data)
        if kind == "image":
            return await self._run(self.watermarker.watermark_image, data), "image"
        if kind == "video":
            return await self._run(self.watermarker.watermark_video, data), "video"
        return data, None

    async def process_audio_bytes(self, data: bytes, content_type: str) -> bytes:
        if len(data) > self.settings.max_media_bytes:
            raise WatermarkError(
                f"Media is {len(data)} bytes, over the {self.settings.max_media_bytes} byte limit"
            )
        return await self._run(
            self.audio_watermarker.watermark_audio,
            data,
            content_type,
        )

    async def _fetch_remote(self, client: httpx.AsyncClient, url: str) -> bytes:
        if not url.lower().startswith(("http://", "https://")):
            raise WatermarkError(f"Unsupported image URL: {url}")
        try:
            async with client.stream(
                "GET",
                url,
                headers={"accept-encoding": "identity"},
                follow_redirects=True,
                timeout=httpx.Timeout(self.settings.remote_fetch_timeout),
            ) as response:
                response.raise_for_status()
                chunks: list[bytes] = []
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > self.settings.max_media_bytes:
                        raise WatermarkError("Remote image exceeds the media size limit")
                    chunks.append(chunk)
                return b"".join(chunks)
        except httpx.HTTPError as exc:
            raise WatermarkError(f"Could not fetch upstream image URL: {exc}") from exc

    async def _run(self, function: Any, *args: Any) -> Any:
        try:
            return await run_in_threadpool(function, *args)
        except WatermarkError:
            raise
        except Exception as exc:
            logger.exception("Watermarking failed")
            raise WatermarkError(str(exc)) from exc

    @property
    def audio_watermarker(self) -> AudioSealWatermarker:
        if self._audio_watermarker is None:
            self._audio_watermarker = get_audio_watermarker()
        return self._audio_watermarker
