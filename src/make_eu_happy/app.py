from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from .media import MediaProcessor, WatermarkError
from .settings import Settings, get_settings

logger = logging.getLogger(__name__)

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
}
MEDIA_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]
CONDITIONAL_HEADERS = {"range", "if-range", "if-none-match", "if-modified-since"}


def is_image_path(path: str) -> bool:
    normalized = path.rstrip("/")
    return normalized.endswith(("/images/generations", "/images/edits", "/images/variations"))


def is_video_content_path(path: str) -> bool:
    parts = [part for part in path.split("/") if part]
    return len(parts) >= 4 and parts[-3] == "videos" and parts[-1] == "content"


def is_audio_path(path: str) -> bool:
    return path.rstrip("/").endswith("/audio/speech")


def upstream_path(base_url: str, request_path: str) -> str:
    """Avoid duplicating a base path such as /v1 or /api/v1."""
    base_path = urlsplit(base_url).path.rstrip("/")
    if not base_path:
        return request_path
    if request_path == base_path:
        return ""
    if request_path.startswith(base_path + "/"):
        return request_path[len(base_path) :]

    last_segment = base_path.rsplit("/", 1)[-1]
    first_segment = request_path.lstrip("/").split("/", 1)[0]
    if last_segment and first_segment == last_segment:
        return "/" + request_path[len(first_segment) + 1 :].lstrip("/")
    return request_path


def _request_headers(headers: Mapping[str, str], *, buffered: bool = False) -> dict[str, str]:
    dropped = {"host", "content-length", "accept-encoding"}
    if buffered:
        dropped |= CONDITIONAL_HEADERS
    forwarded = {
        key: value
        for key, value in headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() not in dropped
    }
    # Keep upstream responses byte-exact for watermarking and pass-through.
    forwarded["accept-encoding"] = "identity"
    return forwarded


def _response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
        and key.lower() not in {"content-length", "content-encoding"}
    }


def _error_response(status_code: int, message: str, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "code": error_type,
            }
        },
    )


def create_app(
    settings: Settings | None = None,
    processor: MediaProcessor | None = None,
    upstream_transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_processor = processor or MediaProcessor(settings=app_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.client = httpx.AsyncClient(
            transport=upstream_transport,
            timeout=httpx.Timeout(
                app_settings.request_timeout,
                connect=app_settings.connect_timeout,
            ),
            follow_redirects=False,
        )
        try:
            yield
        finally:
            await app.state.client.aclose()

    app = FastAPI(title="make-eu-happy", version="0.1.0", lifespan=lifespan)
    app.state.settings = app_settings
    app.state.processor = app_processor

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.api_route("/{path:path}", methods=MEDIA_METHODS)
    async def proxy(path: str, request: Request) -> Response:
        raw_path = request.scope.get("raw_path")
        request_path = raw_path.decode("ascii") if raw_path else f"/{path}"
        upstream_url = app_settings.upstream_base_url.rstrip("/") + upstream_path(
            app_settings.upstream_base_url, request_path
        )
        if request.url.query:
            upstream_url += f"?{request.url.query}"

        body = await request.body()
        image_request = is_image_path(request_path)
        audio_request = is_audio_path(request_path)
        should_buffer = request.method in {"GET", "POST"} and (
            image_request or audio_request or is_video_content_path(request_path)
        )
        headers = _request_headers(request.headers, buffered=should_buffer)

        client: httpx.AsyncClient = app.state.client
        upstream_request = client.build_request(
            method=request.method,
            url=upstream_url,
            headers=headers,
            content=body,
        )
        try:
            upstream_response = await client.send(
                upstream_request,
                stream=not should_buffer,
                follow_redirects=should_buffer,
            )
        except httpx.HTTPError as exc:
            logger.warning("Upstream request failed: %s", exc)
            return _error_response(502, f"Upstream request failed: {exc}", "upstream_error")

        if not should_buffer:
            if upstream_response.is_stream_consumed:
                return Response(
                    content=upstream_response.content,
                    status_code=upstream_response.status_code,
                    headers=_response_headers(upstream_response.headers),
                )
            return StreamingResponse(
                upstream_response.aiter_raw(),
                status_code=upstream_response.status_code,
                headers=_response_headers(upstream_response.headers),
                background=BackgroundTask(upstream_response.aclose),
            )

        try:
            content = await upstream_response.aread()
        finally:
            await upstream_response.aclose()

        response_headers = _response_headers(upstream_response.headers)
        if upstream_response.status_code >= 400:
            return Response(
                content=content,
                status_code=upstream_response.status_code,
                headers=response_headers,
            )

        content_type = upstream_response.headers.get("content-type", "")
        try:
            if image_request and "json" in content_type.lower():
                payload = json.loads(content)
                if not isinstance(payload, dict):
                    raise WatermarkError("Upstream image response was not a JSON object")
                payload, changed = await app_processor.process_image_payload(payload, client)
                if changed:
                    content = json.dumps(payload).encode()
                    response_headers["x-make-eu-happy-watermark"] = "videoseal-256"
            elif audio_request:
                content = await app_processor.process_audio_bytes(content, content_type)
                response_headers["x-make-eu-happy-watermark"] = "audioseal-16"
            elif image_request or is_video_content_path(request_path):
                content, kind = await app_processor.process_media_bytes(content, client)
                if kind is not None:
                    response_headers["x-make-eu-happy-watermark"] = "videoseal-256"
                    if kind == "video":
                        response_headers["content-type"] = "video/mp4"
                else:
                    raise WatermarkError(
                        f"Unrecognized generated media (content-type {content_type!r})"
                    )
        except (WatermarkError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.exception("Generated media could not be watermarked")
            if app_settings.fail_closed:
                return _error_response(
                    502,
                    f"Watermarking failed for generated media: {exc}",
                    "watermark_error",
                )

        return Response(
            content=content,
            status_code=upstream_response.status_code,
            headers=response_headers,
        )

    return app


app = create_app()
