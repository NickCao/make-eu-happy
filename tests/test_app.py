from __future__ import annotations

import base64
import io
import json
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from make_eu_happy.app import create_app, upstream_path
from make_eu_happy.media import MediaProcessor
from make_eu_happy.settings import Settings


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (20, 40, 80)).save(buffer, format="PNG")
    return buffer.getvalue()


def _gradient_png_bytes(size: int = 128) -> bytes:
    yy, xx = np.mgrid[0:size, 0:size]
    array = np.stack([xx, yy, (xx + yy) // 2], axis=-1).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeWatermarker:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.image_calls = 0
        self.video_calls = 0
        self.audio_calls = 0

    def watermark_image(self, data: bytes) -> bytes:
        self.image_calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return b"watermarked-image"

    def watermark_video(self, data: bytes) -> bytes:
        self.video_calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return b"\x00\x00\x00\x18ftypmp42watermarked-video"

    def watermark_audio(self, data: bytes, content_type: str) -> bytes:
        self.audio_calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return b"watermarked-audio"


@pytest.mark.parametrize(
    ("base", "path", "expected"),
    [
        ("https://upstream.test", "/v1/models", "/v1/models"),
        ("https://upstream.test/v1", "/v1/models", "/models"),
        ("https://upstream.test/api/v1", "/v1/models", "/models"),
        ("https://upstream.test/api", "/v1/models", "/v1/models"),
        ("https://upstream.test/api/v1", "/api/v1/models", "/models"),
        ("https://upstream.test/v1", "/v1", ""),
    ],
)
def test_upstream_path_avoids_duplicate_prefixes(base: str, path: str, expected: str) -> None:
    assert upstream_path(base, path) == expected


async def _request(
    handler: Any,
    method: str,
    path: str,
    *,
    watermarker: FakeWatermarker | None = None,
    processor: MediaProcessor | None = None,
    settings: Settings | None = None,
    **kwargs: Any,
) -> tuple[httpx.Response, list[httpx.Request]]:
    captured: list[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return handler(request)

    app_settings = settings or Settings(upstream_base_url="https://upstream.test")
    if processor is None:
        fake = watermarker or FakeWatermarker()
        processor = MediaProcessor(
            watermarker=fake,
            audio_watermarker=fake,
            settings=app_settings,
        )
    app = create_app(
        settings=app_settings,
        processor=processor,
        upstream_transport=httpx.MockTransport(recording_handler),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway",
        ) as client:
            response = await client.request(method, path, **kwargs)
    return response, captured


@pytest.mark.asyncio
async def test_transparent_pass_through_forwards_authorization() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer sk-client-key"
        assert request.headers["api-key"] == "azure-key"
        assert request.headers["openai-organization"] == "org-123"
        assert str(request.url) == "https://upstream.test/v1/models"
        return httpx.Response(200, json={"data": []})

    response, _ = await _request(
        handler,
        "GET",
        "/v1/models",
        headers={
            "Authorization": "Bearer sk-client-key",
            "api-key": "azure-key",
            "OpenAI-Organization": "org-123",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"data": []}


@pytest.mark.asyncio
async def test_upstream_base_url_may_include_v1() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://upstream.test/v1/models"
        return httpx.Response(200, json={"data": []})

    response, _ = await _request(
        handler,
        "GET",
        "/v1/models",
        settings=Settings(upstream_base_url="https://upstream.test/v1"),
    )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_image_generation_is_watermarked_without_rewriting_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body == {"model": "gpt-image-1", "prompt": "a fox"}
        return httpx.Response(
            200,
            json={"created": 1, "data": [{"b64_json": base64.b64encode(_png_bytes()).decode()}]},
        )

    watermarker = FakeWatermarker()
    response, _ = await _request(
        handler,
        "POST",
        "/v1/images/generations",
        watermarker=watermarker,
        json={"model": "gpt-image-1", "prompt": "a fox"},
    )

    assert response.status_code == 200
    assert response.headers["x-make-eu-happy-watermark"] == "videoseal-256"
    assert base64.b64decode(response.json()["data"][0]["b64_json"]) == b"watermarked-image"
    assert watermarker.image_calls == 1


@pytest.mark.asyncio
async def test_video_content_follows_upstream_redirect() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://upstream.test/v1/videos/video_123/content":
            return httpx.Response(
                302,
                headers={"location": "https://cdn.test/video.mp4"},
            )
        assert str(request.url) == "https://cdn.test/video.mp4"
        return httpx.Response(
            200,
            content=b"\x00\x00\x00\x18ftypmp42original",
            headers={"content-type": "video/webm"},
        )

    watermarker = FakeWatermarker()
    response, _ = await _request(
        handler,
        "GET",
        "/v1/videos/video_123/content",
        watermarker=watermarker,
    )

    assert response.status_code == 200
    assert response.content == b"\x00\x00\x00\x18ftypmp42watermarked-video"
    assert watermarker.video_calls == 1


@pytest.mark.asyncio
async def test_video_content_is_watermarked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://upstream.test/v1/videos/video_123/content"
        assert "range" not in request.headers
        return httpx.Response(
            200,
            content=b"\x00\x00\x00\x18ftypmp42original",
            headers={"content-type": "video/mp4"},
        )

    watermarker = FakeWatermarker()
    response, _ = await _request(
        handler,
        "GET",
        "/v1/videos/video_123/content",
        watermarker=watermarker,
        headers={"Range": "bytes=0-10"},
    )

    assert response.status_code == 200
    assert response.content == b"\x00\x00\x00\x18ftypmp42watermarked-video"
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["x-make-eu-happy-watermark"] == "videoseal-256"
    assert watermarker.video_calls == 1


@pytest.mark.asyncio
async def test_unrecognized_video_content_is_fail_closed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"<html>not a video</html>",
            headers={"content-type": "text/html"},
        )

    response, _ = await _request(
        handler,
        "GET",
        "/v1/videos/video_123/content",
    )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "watermark_error"


@pytest.mark.asyncio
async def test_image_endpoint_with_unknown_media_is_fail_closed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"not media",
            headers={"content-type": "application/octet-stream"},
        )

    response, _ = await _request(handler, "POST", "/v1/images/generations", json={})

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "watermark_error"


@pytest.mark.asyncio
async def test_audio_speech_is_watermarked_without_rewriting_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {
            "model": "gpt-4o-mini-tts",
            "input": "hello",
        }
        return httpx.Response(
            200,
            content=b"mp3-audio",
            headers={"content-type": "audio/mpeg"},
        )

    watermarker = FakeWatermarker()
    response, _ = await _request(
        handler,
        "POST",
        "/v1/audio/speech",
        watermarker=watermarker,
        json={"model": "gpt-4o-mini-tts", "input": "hello"},
    )

    assert response.content == b"watermarked-audio"
    assert response.headers["x-make-eu-happy-watermark"] == "audioseal-16"
    assert watermarker.image_calls == 0
    assert watermarker.video_calls == 0
    assert watermarker.audio_calls == 1


@pytest.mark.asyncio
async def test_upstream_error_is_passed_through() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "invalid key", "type": "invalid_request_error"}},
        )

    response, _ = await _request(handler, "POST", "/v1/images/generations", json={})

    assert response.status_code == 401
    assert response.json()["error"]["message"] == "invalid key"


@pytest.mark.asyncio
async def test_watermark_failure_is_fail_closed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"b64_json": "aGVsbG8="}]})

    response, _ = await _request(
        handler,
        "POST",
        "/v1/images/generations",
        watermarker=FakeWatermarker(fail=True),
        json={"model": "gpt-image-1", "prompt": "a fox"},
    )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "watermark_error"


@pytest.mark.asyncio
async def test_audio_watermark_failure_is_fail_closed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"mp3-audio",
            headers={"content-type": "audio/mpeg"},
        )

    response, _ = await _request(
        handler,
        "POST",
        "/v1/audio/speech",
        watermarker=FakeWatermarker(fail=True),
        json={"model": "gpt-4o-mini-tts", "input": "hello"},
    )

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "watermark_error"


@pytest.mark.asyncio
async def test_url_only_image_response_is_fetched_and_inlined() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://cdn.test/image.png":
            return httpx.Response(
                200,
                content=_png_bytes(),
                headers={"content-type": "image/png"},
            )
        return httpx.Response(
            200,
            json={"created": 1, "data": [{"url": "https://cdn.test/image.png"}]},
        )

    response, _ = await _request(
        handler,
        "POST",
        "/v1/images/generations",
        json={"model": "gpt-image-1", "prompt": "a fox", "response_format": "url"},
    )

    assert response.status_code == 200
    entry = response.json()["data"][0]
    assert entry["url"] is None
    assert base64.b64decode(entry["b64_json"]) == b"watermarked-image"


@pytest.mark.integration
async def test_real_watermarker_end_to_end_image() -> None:
    original = _gradient_png_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"created": 1, "data": [{"b64_json": base64.b64encode(original).decode()}]},
        )

    settings = Settings(upstream_base_url="https://upstream.test")
    response, _ = await _request(
        handler,
        "POST",
        "/v1/images/generations",
        processor=MediaProcessor(settings=settings),
        settings=settings,
        json={"model": "gpt-image-1", "prompt": "a fox"},
    )

    assert response.status_code == 200
    assert response.headers["x-make-eu-happy-watermark"] == "videoseal-256"
    watermarked = base64.b64decode(response.json()["data"][0]["b64_json"])
    assert watermarked != original
    with Image.open(io.BytesIO(watermarked)) as image:
        assert image.size == (128, 128)
