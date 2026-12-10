from __future__ import annotations

import io
import logging
import sys
import threading
from fractions import Fraction
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import av
import httpx
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from .settings import Settings, get_settings

logger = logging.getLogger(__name__)


def _patch_timm_functional_tensor() -> None:
    """Keep timm 0.9.16 importable with torchvision that dropped the old module."""
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
    except ModuleNotFoundError:
        try:
            from torchvision.transforms import _functional_tensor as functional_tensor
        except ModuleNotFoundError:
            return
        sys.modules["torchvision.transforms.functional_tensor"] = functional_tensor


_patch_timm_functional_tensor()

from videoseal.augmentation.augmenter import get_dummy_augmenter  # noqa: E402
from videoseal.models import Videoseal, build_embedder, build_extractor  # noqa: E402
from videoseal.modules.jnd import JND  # noqa: E402


def sniff_media(data: bytes) -> str | None:
    """Return 'image' or 'video' based on magic bytes, else None."""
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "video"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "video"
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        return "image"
    except Exception:
        return None


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class VideoSealWatermarker:
    """Lazy VideoSeal 1.0 image/video watermarker."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._model: Videoseal | None = None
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
        card_path = Path(
            str(files("videoseal").joinpath("cards", f"{self.settings.videoseal_model}.yaml"))
        )
        if not card_path.is_file():
            raise FileNotFoundError(f"VideoSeal model card not found: {card_path}")

        cfg = OmegaConf.load(str(card_path))
        args = cfg.args
        nbits = int(args.nbits)
        img_size = int(args.get("img_size_proc", args.get("img_size_extractor", 256)))

        embedder = build_embedder(
            cfg.embedder.model,
            cfg.embedder.params,
            nbits,
            int(args.get("hidden_size_multiplier", 2)),
        )
        extractor = build_extractor(cfg.extractor.model, cfg.extractor.params, img_size, nbits)
        attenuation = (
            JND(in_channels=1, out_channels=1)
            if str(args.attenuation).lower().startswith("jnd")
            else None
        )
        model = Videoseal(
            embedder=embedder,
            detector=extractor,
            augmenter=get_dummy_augmenter(),
            attenuation=attenuation,
            scaling_w=float(args.scaling_w),
            scaling_i=float(args.scaling_i),
            img_size=img_size,
            chunk_size=int(args.videoseal_chunk_size),
            step_size=int(args.videoseal_step_size),
        )

        checkpoint_path = self._checkpoint_path(cfg)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("model", checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            logger.warning(
                "VideoSeal checkpoint mismatch (missing=%s, unexpected=%s)",
                len(missing),
                len(unexpected),
            )

        self._device = _resolve_device(self.settings.device)
        model.eval().to(self._device)
        self._message = torch.tensor(
            self.settings.payload_bits(self.settings.videoseal_message, nbits),
            dtype=torch.long,
        )
        self._model = model
        logger.info(
            "Loaded %s on %s with %d-bit payload",
            self.settings.videoseal_model,
            self._device,
            self._message.numel(),
        )

    def _checkpoint_path(self, cfg: object) -> Path:
        configured = self.settings.videoseal_checkpoint_path
        if configured is not None:
            return configured.expanduser()

        card_checkpoint = getattr(cfg, "checkpoint_path", None)
        url = str(card_checkpoint or self.settings.videoseal_checkpoint_url)
        path = Path(url)
        if path.is_file():
            return path

        destination = self.settings.cache_dir.expanduser() / "models" / Path(url).name
        if destination.is_file() and destination.stat().st_size > 0:
            return destination

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        logger.info("Downloading VideoSeal checkpoint to %s", destination)
        with httpx.stream(
            "GET",
            url,
            follow_redirects=True,
            timeout=httpx.Timeout(60.0, read=300.0),
        ) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                    handle.write(chunk)
        temporary.replace(destination)
        return destination

    def watermark_image(self, data: bytes) -> bytes:
        self.ensure_loaded()
        assert self._model is not None and self._message is not None
        assert self._device is not None

        with self._lock:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                image_format = (image.format or "PNG").upper()
                alpha = image.getchannel("A") if "A" in image.getbands() else None
                rgb = image.convert("RGB")
                array = np.asarray(rgb, dtype=np.float32) / 255.0

            tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
            tensor = tensor.to(self._device)
            with torch.inference_mode():
                watermarked = self._model.embed(
                    tensor,
                    msgs=self._message.unsqueeze(0).to(self._device),
                    is_video=False,
                    lowres_attenuation=True,
                )["imgs_w"]
            output = (
                (watermarked.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255.0)
                .round()
                .astype(np.uint8)
            )
            result = Image.fromarray(output, mode="RGB")
            if alpha is not None and image_format not in {"JPEG", "JPG"}:
                result.putalpha(alpha)

            buffer = io.BytesIO()
            if image_format in {"JPEG", "JPG"}:
                result.save(
                    buffer,
                    format="JPEG",
                    quality=self.settings.image_quality,
                    subsampling=0,
                )
            elif image_format == "WEBP":
                result.save(buffer, format="WEBP", quality=self.settings.image_quality)
            else:
                result.save(buffer, format="PNG")
            return buffer.getvalue()

    def watermark_video(self, data: bytes) -> bytes:
        self.ensure_loaded()
        assert self._model is not None and self._message is not None
        assert self._device is not None

        with self._lock:
            return self._watermark_video_locked(data)

    def _watermark_video_locked(self, data: bytes) -> bytes:
        with av.open(io.BytesIO(data), mode="r") as source:
            video_stream = next(
                (stream for stream in source.streams if stream.type == "video"), None
            )
            if video_stream is None:
                raise ValueError("Input contains no video stream")
            width = video_stream.codec_context.width
            height = video_stream.codec_context.height
            rate = video_stream.average_rate or 30
            audio = self._decode_audio(data)

        output_buffer = io.BytesIO()
        with av.open(output_buffer, mode="w", format="mp4") as target:
            video_out = self._add_video_stream(target, rate, width, height)
            audio_out = self._add_audio_stream(target, audio)

            with av.open(io.BytesIO(data), mode="r") as source:
                video_stream = next(stream for stream in source.streams if stream.type == "video")
                chunk: list[np.ndarray] = []
                next_pts = 0
                for frame in source.decode(video_stream):
                    chunk.append(frame.to_ndarray(format="rgb24"))
                    if len(chunk) >= self.settings.video_chunk_size:
                        next_pts = self._encode_video_chunk(
                            target, video_out, chunk, next_pts, rate
                        )
                        chunk.clear()
                if chunk:
                    self._encode_video_chunk(target, video_out, chunk, next_pts, rate)

            for packet in video_out.encode():
                target.mux(packet)
            if audio is not None and audio_out is not None:
                self._encode_audio(target, audio_out, audio)

        return output_buffer.getvalue()

    def _add_video_stream(
        self, target: av.container.OutputContainer, rate: object, width: int, height: int
    ) -> av.video.stream.VideoStream:
        try:
            stream = target.add_stream("libx264", rate=rate)
            stream.options = {
                "crf": str(self.settings.video_crf),
                "preset": self.settings.video_preset,
            }
        except av.error.FFmpegError:
            logger.warning("libx264 unavailable; falling back to mpeg4")
            stream = target.add_stream("mpeg4", rate=rate)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        return stream

    def _add_audio_stream(
        self, target: av.container.OutputContainer, audio: np.ndarray | None
    ) -> av.audio.stream.AudioStream | None:
        if audio is None:
            return None
        stream = target.add_stream("aac", rate=48000)
        stream.layout = "stereo"
        stream.bit_rate = 128000
        return stream

    def _encode_video_chunk(
        self,
        target: av.container.OutputContainer,
        stream: av.video.stream.VideoStream,
        frames: list[np.ndarray],
        start_pts: int,
        rate: object,
    ) -> int:
        tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0
        tensor = tensor.to(self._device)
        with torch.inference_mode():
            watermarked = self._model.embed(
                tensor,
                msgs=self._message.unsqueeze(0).to(self._device),
                is_video=True,
                lowres_attenuation=True,
            )["imgs_w"]
        output = (
            (watermarked.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.0)
            .round()
            .astype(np.uint8)
        )

        for offset, frame_array in enumerate(output):
            frame = av.VideoFrame.from_ndarray(frame_array, format="rgb24")
            frame.pts = start_pts + offset
            frame.time_base = Fraction(1, 1) / rate
            for packet in stream.encode(frame):
                target.mux(packet)
        return start_pts + len(frames)

    def _decode_audio(self, data: bytes) -> np.ndarray | None:
        try:
            with av.open(io.BytesIO(data), mode="r") as source:
                audio_stream = next(
                    (stream for stream in source.streams if stream.type == "audio"), None
                )
                if audio_stream is None:
                    return None
                resampler = av.AudioResampler(format="fltp", layout="stereo", rate=48000)
                chunks: list[np.ndarray] = []
                for frame in source.decode(audio_stream):
                    for resampled in resampler.resample(frame):
                        chunks.append(resampled.to_ndarray())
                for resampled in resampler.resample(None):
                    chunks.append(resampled.to_ndarray())
                if not chunks:
                    return None
                return np.concatenate(chunks, axis=1)
        except av.error.FFmpegError:
            logger.exception("Could not decode audio; writing video without audio")
            return None

    def _encode_audio(
        self,
        target: av.container.OutputContainer,
        stream: av.audio.stream.AudioStream,
        audio: np.ndarray,
    ) -> None:
        samples_per_frame = 1024
        for start in range(0, audio.shape[1], samples_per_frame):
            block = audio[:, start : start + samples_per_frame]
            if block.shape[1] == 0:
                continue
            frame = av.AudioFrame(format="fltp", layout="stereo", samples=block.shape[1])
            frame.sample_rate = 48000
            frame.pts = start
            frame.time_base = Fraction(1, 48000)
            for plane, samples in zip(frame.planes, block, strict=True):
                plane.update(samples.tobytes())
            for packet in stream.encode(frame):
                target.mux(packet)
        for packet in stream.encode(None):
            target.mux(packet)


@lru_cache
def get_watermarker() -> VideoSealWatermarker:
    return VideoSealWatermarker()
