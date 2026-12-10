# make-eu-happy

A transparent OpenAI-compatible reverse proxy that watermarks generated images,
videos, and speech before returning them. It forwards each request to one
upstream base URL with the caller's own `Authorization`, `api-key`, and
organization headers passed through untouched, so the gateway never needs an
API key.

[VideoSeal](https://github.com/facebookresearch/videoseal) provides a 256-bit
invisible image/video watermark, and
[AudioSeal](https://github.com/facebookresearch/audioseal) provides a 16-bit
speech watermark. Payloads are derived from `MEH_VIDEOSEAL_MESSAGE` and
`MEH_AUDIOSEAL_MESSAGE` (both default to `make-eu-happy`).

## What it does

- Proxies every path and method to `MEH_UPSTREAM_BASE_URL`.
- Forwards `Authorization`, `OpenAI-Organization`, `OpenAI-Project`,
  `Idempotency-Key`, `api-key`, and all other application headers. Only
  hop-by-hop transport headers are rewritten.
- Forwards every request body byte-for-byte unchanged, including prompts,
  uploads, and multipart forms. Watermarking only touches responses.
- Watermarks images returned by `/v1/images/generations`,
  `/v1/images/edits`, and `/v1/images/variations`.
- Watermarks the MP4 returned by `GET /v1/videos/{id}/content`.
- Watermarks `/v1/audio/speech` in MP3, Opus/Ogg, AAC, FLAC, WAV, and raw PCM,
  preserving the requested format and sample rate.
- Streams everything else through unchanged.

If a provider returns URL-only images, the gateway fetches, watermarks, and
inlines them as `b64_json`.

## Run

The only required configuration is the upstream URL. It may be an origin or an
OpenAI-style base URL (`https://api.openai.com` or
`https://api.openai.com/v1`). It defaults to `https://api.openai.com`.

```bash
uv sync
uv run make-eu-happy
```

The first image/video watermark downloads the 218 MB VideoSeal checkpoint; the
first speech watermark downloads the 56 MB AudioSeal generator.

For another provider:

```bash
MEH_UPSTREAM_BASE_URL=https://api.openai.com uv run make-eu-happy
```

Point any OpenAI SDK client at the gateway and keep using the real upstream
key:

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-your-openai-key",
    base_url="http://localhost:4000/v1",
)

image = client.images.generate(model="gpt-image-1", prompt="a red fox in snow")
```

The same works for the video API:

```bash
export OPENAI_API_KEY=sk-...

curl http://localhost:4000/v1/videos \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"sora-2","prompt":"a red fox in snow","seconds":"8"}'

curl http://localhost:4000/v1/videos/<video_id>/content \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  --output watermarked.mp4
```

Speech works the same way and stays in the requested format:

```bash
curl http://localhost:4000/v1/audio/speech \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini-tts","voice":"alloy","input":"Hello","response_format":"mp3"}' \
  --output watermarked.mp3
```

Watermarked responses carry `X-Make-EU-Happy-Watermark: videoseal-256` for
images/videos or `audioseal-16` for speech.

## Docker

```bash
docker build -t make-eu-happy .
docker run --rm -p 4000:4000 \
  -e MEH_UPSTREAM_BASE_URL=https://api.openai.com \
  -v make-eu-happy-models:/data \
  make-eu-happy
```

```bash
podman build -t make-eu-happy .
podman run --rm -p 4000:4000 \
  -e MEH_UPSTREAM_BASE_URL=https://api.openai.com \
  -v make-eu-happy-models:/data \
  make-eu-happy
```

The first image/video request downloads the 218 MB VideoSeal 1.0 checkpoint,
and the first speech request downloads the 56 MB AudioSeal generator. The named
volume keeps both across container restarts. Pass `--gpus all` and set
`MEH_DEVICE=cuda` for GPU inference.

On SELinux hosts, prefer the named volume above. If you bind-mount a host
directory instead, add `:Z` to the mount (or `--security-opt label=disable`).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `MEH_UPSTREAM_BASE_URL` | `https://api.openai.com` | Upstream origin or base URL |
| `MEH_HOST` | `0.0.0.0` | Listen address |
| `MEH_PORT` | `4000` | Listen port |
| `MEH_REQUEST_TIMEOUT` | `600` | Upstream read timeout (seconds) |
| `MEH_VIDEOSEAL_MESSAGE` | `make-eu-happy` | Label hashed into the payload |
| `MEH_VIDEOSEAL_CHECKPOINT_PATH` | unset | Use an existing local checkpoint |
| `MEH_VIDEOSEAL_CHECKPOINT_URL` | Meta CDN URL | Checkpoint download URL |
| `MEH_AUDIOSEAL_MESSAGE` | `make-eu-happy` | Label hashed into the 16-bit payload |
| `MEH_AUDIOSEAL_MODEL` | `audioseal_wm_16bits` | AudioSeal model card name |
| `MEH_AUDIOSEAL_GENERATOR_PATH` | unset | Use an existing local generator |
| `MEH_AUDIO_PCM_SAMPLE_RATE` | `24000` | Sample rate of raw PCM responses |
| `MEH_DEVICE` | `cpu` | `cpu`, `cuda`, or `auto` |
| `MEH_CACHE_DIR` | `~/.cache/make-eu-happy` | Checkpoint cache |
| `MEH_FAIL_CLOSED` | `true` | Return 502 instead of unwatermarked media |
| `MEH_FETCH_REMOTE_IMAGES` | `true` | Fetch URL-only image responses |
| `MEH_IMAGE_QUALITY` | `95` | JPEG/WebP re-encode quality |
| `MEH_VIDEO_CRF` | `23` | H.264 quality (lower is better/larger) |
| `MEH_VIDEO_PRESET` | `veryfast` | x264 preset |
| `MEH_VIDEO_CHUNK_SIZE` | `32` | Frames held in memory per video chunk |
| `MEH_MAX_MEDIA_BYTES` | `536870912` | Per-item media size limit |

The gateway stores no secrets. Keep it behind TLS and network controls,
because anyone who can reach it can spend against the upstream URL with their
own key.

## Development

```bash
uv run ruff check .
uv run pytest
uv run pytest -m integration   # downloads the real checkpoint
```

`uv` is the only supported project manager. VideoSeal's PyPI metadata requires
`decord`, which has no wheels for modern Python; `pyproject.toml` overrides
VideoSeal's metadata because inference does not need `decord`.

## Limitations

- Only responses are modified. Prompts, uploads, and every other request byte
  are forwarded unchanged.
- AudioSeal detection survives MP3/AAC/Opus re-encoding, but the exact 16-bit
  payload can lose a few bits under heavy AAC compression.
- Video processing buffers the full MP4 and is CPU-heavy. Use a GPU and a
  request timeout suitable for your media sizes in production.
- An invisible watermark is not a full provenance record. Pair it with signed
  C2PA metadata for EU AI Act transparency workflows.
