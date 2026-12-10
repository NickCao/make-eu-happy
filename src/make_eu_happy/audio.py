from __future__ import annotations

import io
import logging
import os
import threading
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import av
import numpy as np
import torch

from .settings import Settings, get_settings

os.environ.setdefault("NO_TORCH_COMPILE", "1")

from audioseal import AudioSeal  # noqa: E402
from audioseal.models import AudioSealWM  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioFormat:
    container: str
    codec: str
    default_bit_rate: int | None = None
    pcm: bool = False


MP3 = AudioFormat("mp3", "libmp3lame", 128_000)
OPUS = AudioFormat("ogg", "libopus", 64_000)
AAC = AudioFormat("adts", "aac", 128_000)
FLAC = AudioFormat("flac", "flac")
WAV = AudioFormat("wav", "pcm_s16le")
PCM = AudioFormat("", "", pcm=True)
MP4_AAC = AudioFormat("mp4", "aac", 128_000)
WEBM_OPUS = AudioFormat("webm", "libopus", 64_000)

AUDIO_FORMATS = {
    "audio/mpeg": MP3,
    "audio/mp3": MP3,
    "audio/x-mp3": MP3,
    "audio/x-mpeg": MP3,
    "audio/ogg": OPUS,
    "audio/opus": OPUS,
    "audio/aac": AAC,
    "audio/x-aac": AAC,
    "audio/mp4": MP4_AAC,
    "audio/x-m4a": MP4_AAC,
    "audio/m4a": MP4_AAC,
    "audio/flac": FLAC,
    "audio/x-flac": FLAC,
    "audio/wav": WAV,
    "audio/x-wav": WAV,
    "audio/wave": WAV,
    "audio/x-wave": WAV,
    "audio/vnd.wave": WAV,
    "audio/webm": WEBM_OPUS,
}
PCM_TYPES = {"application/octet-stream", "audio/pcm", "audio/l16", "audio/x-pcm"}


def audio_format(content_type: str, data: bytes) -> AudioFormat | None:
    if data[:4] == b"RIFF":
        return WAV
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime in PCM_TYPES:
        if data[:3] == b"ID3":
            return MP3
        if data[:4] == b"OggS":
            return OPUS
        if data[:4] == b"fLaC":
            return FLAC
        if data[4:8] == b"ftyp":
            return MP4_AAC
        if data[:4] == b"\x1a\x45\xdf\xa3":
            return WEBM_OPUS
        return PCM
    return AUDIO_FORMATS.get(mime)


class AudioSealWatermarker:
    """Lazy AudioSeal 16-bit speech watermarker."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model: AudioSealWM | None = None
        self._message: torch.Tensor | None = None
        self._device: torch.device | None = None
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            self._load_locked()

    def _load_locked(self) -> None:
        os.environ.setdefault("AUDIOSEAL_CACHE_DIR", str(self.settings.cache_dir.expanduser()))
        configured = self.settings.audioseal_generator_path
        source = (
            str(configured.expanduser())
            if configured is not None
            else self.settings.audioseal_model
        )
        model = AudioSeal.load_generator(str(source))
        self._device = _resolve_device(self.settings.device)
        model.eval().to(self._device)

        nbits = int(model.msg_processor.nbits) if model.msg_processor is not None else 16
        self._message = torch.tensor(
            self.settings.payload_bits(self.settings.audioseal_message, nbits),
            dtype=torch.long,
        )
        self._model = model
        logger.info(
            "Loaded %s on %s with %d-bit payload",
            source,
            self._device,
            nbits,
        )

    def watermark_audio(self, data: bytes, content_type: str) -> bytes:
        fmt = audio_format(content_type, data)
        if fmt is None:
            raise ValueError(f"Unsupported audio type: {content_type!r}")

        waveform, sample_rate, source_bit_rate = self._decode(data, fmt)
        self.ensure_loaded()
        assert self._model is not None and self._message is not None
        assert self._device is not None

        with self._lock:
            tensor = torch.from_numpy(waveform).unsqueeze(0).to(self._device)
            message = self._message.unsqueeze(0).to(self._device)
            with torch.inference_mode():
                watermarked = self._model(tensor, message=message)
            output = watermarked[0, 0].cpu().numpy()

        output = np.clip(output, -1.0, 1.0).astype(np.float32)
        return self._encode(output[np.newaxis, :], sample_rate, fmt, source_bit_rate)

    def _decode(self, data: bytes, fmt: AudioFormat) -> tuple[np.ndarray, int, int | None]:
        if fmt.pcm:
            if len(data) % 2:
                raise ValueError("Raw PCM data has an odd number of bytes")
            samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            if samples.size == 0:
                raise ValueError("Audio response is empty")
            return samples[np.newaxis, :], self.settings.audio_pcm_sample_rate, None

        try:
            with av.open(io.BytesIO(data), mode="r") as container:
                stream = next(
                    (item for item in container.streams if item.type == "audio"),
                    None,
                )
                if stream is None:
                    raise ValueError("Audio response contains no audio stream")
                sample_rate = int(
                    stream.codec_context.sample_rate or getattr(stream, "rate", 0) or 24_000
                )
                source_bit_rate = int(stream.bit_rate or stream.codec_context.bit_rate or 0) or None
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
                chunks: list[np.ndarray] = []
                for frame in container.decode(stream):
                    chunks.extend(resampled.to_ndarray() for resampled in resampler.resample(frame))
                chunks.extend(resampled.to_ndarray() for resampled in resampler.resample(None))
        except av.error.FFmpegError as exc:
            raise ValueError(f"Could not decode audio: {exc}") from exc

        if not chunks:
            raise ValueError("Audio response decoded to no samples")
        waveform = np.concatenate(chunks, axis=1)
        if waveform.shape[1] == 0:
            raise ValueError("Audio response decoded to no samples")
        return waveform, sample_rate, source_bit_rate

    def _encode(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        fmt: AudioFormat,
        source_bit_rate: int | None,
    ) -> bytes:
        if fmt.pcm:
            pcm = np.round(np.clip(waveform[0], -1.0, 1.0) * 32767).astype("<i2")
            return pcm.tobytes()

        buffer = io.BytesIO()
        try:
            with av.open(buffer, mode="w", format=fmt.container) as container:
                stream = container.add_stream(fmt.codec, rate=sample_rate)
                stream.layout = "mono"
                bit_rate = source_bit_rate or fmt.default_bit_rate
                if bit_rate is not None and fmt.codec not in {"flac", "pcm_s16le"}:
                    stream.bit_rate = bit_rate

                samples = waveform[0]
                block_size = 1024
                for start in range(0, len(samples), block_size):
                    block = samples[start : start + block_size]
                    frame = av.AudioFrame(format="fltp", layout="mono", samples=len(block))
                    frame.sample_rate = sample_rate
                    frame.pts = start
                    frame.time_base = Fraction(1, sample_rate)
                    frame.planes[0].update(block.astype(np.float32).tobytes())
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode(None):
                    container.mux(packet)
        except av.error.FFmpegError as exc:
            raise ValueError(f"Could not encode watermarked audio: {exc}") from exc

        return buffer.getvalue()


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@lru_cache
def get_audio_watermarker() -> AudioSealWatermarker:
    return AudioSealWatermarker()
