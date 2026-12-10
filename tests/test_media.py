from __future__ import annotations

import base64
import io

import httpx
import pytest
from PIL import Image

from make_eu_happy.media import MediaProcessor, WatermarkError
from make_eu_happy.settings import Settings


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (20, 40, 80)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeWatermarker:
    def watermark_image(self, data: bytes) -> bytes:
        return b"watermarked-image"

    def watermark_video(self, data: bytes) -> bytes:
        return b"\x00\x00\x00\x18ftypmp42watermarked-video"


@pytest.mark.asyncio
async def test_watermarks_inline_image_payload() -> None:
    processor = MediaProcessor(watermarker=FakeWatermarker(), settings=Settings())
    payload = {"data": [{"b64_json": base64.b64encode(_png_bytes()).decode()}]}

    async with httpx.AsyncClient() as client:
        result, changed = await processor.process_image_payload(payload, client)

    assert changed is True
    assert result["data"][0]["url"] is None
    assert base64.b64decode(result["data"][0]["b64_json"]) == b"watermarked-image"


@pytest.mark.asyncio
async def test_fetches_url_images() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://cdn.test/image.png"
        return httpx.Response(200, content=_png_bytes(), headers={"content-type": "image/png"})

    processor = MediaProcessor(watermarker=FakeWatermarker(), settings=Settings())
    payload = {"data": [{"url": "https://cdn.test/image.png"}]}

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result, changed = await processor.process_image_payload(payload, client)

    assert changed is True
    assert result["data"][0]["url"] is None
    assert base64.b64decode(result["data"][0]["b64_json"]) == b"watermarked-image"


@pytest.mark.asyncio
async def test_media_bytes_dispatch() -> None:
    processor = MediaProcessor(watermarker=FakeWatermarker(), settings=Settings())

    async with httpx.AsyncClient() as client:
        image, image_kind = await processor.process_media_bytes(_png_bytes(), client)
        video, video_kind = await processor.process_media_bytes(
            b"\x00\x00\x00\x18ftypmp42original", client
        )
        untouched, unknown_kind = await processor.process_media_bytes(b"not media", client)

    assert image == b"watermarked-image"
    assert image_kind == "image"
    assert video.endswith(b"watermarked-video")
    assert video_kind == "video"
    assert untouched == b"not media"
    assert unknown_kind is None


@pytest.mark.asyncio
async def test_size_limit_raises() -> None:
    processor = MediaProcessor(
        watermarker=FakeWatermarker(),
        settings=Settings(max_media_bytes=4),
    )

    async with httpx.AsyncClient() as client:
        with pytest.raises(WatermarkError):
            await processor.process_media_bytes(_png_bytes(), client)
