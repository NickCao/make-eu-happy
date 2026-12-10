from __future__ import annotations

import io
import os
from fractions import Fraction
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from make_eu_happy.audio import (
    AAC,
    FLAC,
    MP3,
    MP4_AAC,
    OPUS,
    PCM,
    WAV,
    WEBM_OPUS,
    AudioFormat,
    AudioSealWatermarker,
    audio_format,
)
from make_eu_happy.settings import Settings


def _waveform(seconds: float = 1.0, rate: int = 24_000) -> np.ndarray:
    time = np.arange(int(seconds * rate)) / rate
    return (0.2 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)


def _encode_source(
    waveform: np.ndarray,
    fmt: AudioFormat,
    rate: int = 24_000,
) -> bytes:
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=fmt.container) as container:
        stream = container.add_stream(fmt.codec, rate=rate)
        stream.layout = "mono"
        if fmt.default_bit_rate is not None:
            stream.bit_rate = fmt.default_bit_rate
        for start in range(0, len(waveform), 1024):
            block = waveform[start : start + 1024]
            frame = av.AudioFrame(format="fltp", layout="mono", samples=len(block))
            frame.sample_rate = rate
            frame.pts = start
            frame.time_base = Fraction(1, rate)
            frame.planes[0].update(block.tobytes())
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buffer.getvalue()


def _pcm_bytes(waveform: np.ndarray) -> bytes:
    return np.round(np.clip(waveform, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def _decode(data: bytes) -> tuple[np.ndarray, int]:
    with av.open(io.BytesIO(data), mode="r") as container:
        stream = next(item for item in container.streams if item.type == "audio")
        rate = int(stream.codec_context.sample_rate or stream.rate)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=rate)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            chunks.extend(item.to_ndarray() for item in resampler.resample(frame))
        chunks.extend(item.to_ndarray() for item in resampler.resample(None))
    return np.concatenate(chunks, axis=1), rate


def test_audio_format_mapping() -> None:
    assert audio_format("audio/mpeg", b"") is MP3
    assert audio_format("audio/wav", b"") is WAV
    assert audio_format("audio/flac", b"") is FLAC
    assert audio_format("audio/aac", b"") is AAC
    assert audio_format("audio/ogg", b"") is OPUS


def test_audio_format_sniffing() -> None:
    assert audio_format("application/octet-stream", b"RIFFxxxxWAVE") is WAV
    assert audio_format("application/octet-stream", b"ID3xxxx") is MP3
    assert audio_format("application/octet-stream", b"OggSxxxx") is OPUS
    assert audio_format("application/octet-stream", b"fLaCxxxx") is FLAC
    assert audio_format("application/octet-stream", b"\x00\x00\x00\x18ftypmp42") is MP4_AAC
    assert audio_format("application/octet-stream", b"\x1a\x45\xdf\xa3rest") is WEBM_OPUS
    assert audio_format("application/octet-stream", b"\x00\x01\x02\x03") is PCM
    assert audio_format("application/octet-stream", b"\xff\xff\xff\xff") is PCM
    assert audio_format("application/pdf", b"\x00\x01") is None


class FakeModel:
    msg_processor = SimpleNamespace(nbits=16)

    def __call__(self, waveform: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        return waveform + 0.01


def _watermarker_with_fake_model() -> AudioSealWatermarker:
    watermarker = AudioSealWatermarker(settings=Settings())
    watermarker._model = FakeModel()  # type: ignore[assignment]
    watermarker._device = torch.device("cpu")
    watermarker._message = torch.zeros(1, 16, dtype=torch.long)
    return watermarker


def test_raw_pcm_is_watermarked_and_keeps_length() -> None:
    source = _pcm_bytes(_waveform())
    result = _watermarker_with_fake_model().watermark_audio(source, "audio/pcm")

    assert len(result) == len(source)
    assert result != source
    assert abs(int.from_bytes(result[:2], "little", signed=True)) > 0


@pytest.mark.parametrize(
    ("fmt", "content_type"),
    [
        (WAV, "audio/wav"),
        (FLAC, "audio/flac"),
        (MP3, "audio/mpeg"),
        (AAC, "audio/aac"),
        (MP4_AAC, "audio/mp4"),
        (WEBM_OPUS, "audio/webm"),
    ],
)
def test_container_formats_roundtrip(fmt: AudioFormat, content_type: str) -> None:
    source = _encode_source(_waveform(), fmt)
    result = _watermarker_with_fake_model().watermark_audio(source, content_type)

    decoded, rate = _decode(result)
    assert decoded.shape[1] > 0
    assert rate > 0
    assert result != source


@pytest.mark.integration
def test_real_audioseal_all_formats_detects_payload() -> None:
    from audioseal import AudioSeal

    settings = Settings()
    os.environ.setdefault("AUDIOSEAL_CACHE_DIR", str(settings.cache_dir.expanduser()))
    detector = AudioSeal.load_detector("audioseal_detector_16bits")
    detector.eval()

    watermarker = AudioSealWatermarker(settings=settings)
    waveform = _waveform()
    cases = [
        (WAV, "audio/wav"),
        (FLAC, "audio/flac"),
        (MP3, "audio/mpeg"),
        (AAC, "audio/aac"),
        (MP4_AAC, "audio/mp4"),
        (WEBM_OPUS, "audio/webm"),
    ]
    for fmt, content_type in cases:
        watermarked = watermarker.watermark_audio(_encode_source(waveform, fmt), content_type)
        decoded, _ = _decode(watermarked)
        with torch.inference_mode():
            score, message = detector.detect_watermark(torch.from_numpy(decoded).unsqueeze(0))
        assert float(score) > 0.5, content_type
        matched = int((message.long() == watermarker._message.unsqueeze(0)).sum())
        if fmt is AAC:
            assert matched >= 9, content_type
        else:
            assert matched == 16, content_type

    pcm = watermarker.watermark_audio(_pcm_bytes(waveform), "audio/pcm")
    decoded = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    with torch.inference_mode():
        score, message = detector.detect_watermark(
            torch.from_numpy(decoded[np.newaxis, np.newaxis, :])
        )
    assert float(score) > 0.5
    assert bool((message.long() == watermarker._message.unsqueeze(0)).all())
