from __future__ import annotations

import io
from fractions import Fraction

import av
import numpy as np
import pytest
import torch
from PIL import Image

from make_eu_happy.settings import Settings
from make_eu_happy.watermark import VideoSealWatermarker, sniff_media


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (20, 40, 80)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_sniff_media() -> None:
    assert sniff_media(_png_bytes()) == "image"
    assert sniff_media(b"\x00\x00\x00\x18ftypmp42") == "video"
    assert sniff_media(b"not media") is None


class FakeModel:
    def embed(self, imgs: torch.Tensor, **kwargs: object) -> dict[str, torch.Tensor]:
        return {"imgs_w": imgs + 0.05}


def _watermarker_with_fake_model() -> VideoSealWatermarker:
    watermarker = VideoSealWatermarker(settings=Settings())
    watermarker._model = FakeModel()  # type: ignore[assignment]
    watermarker._device = torch.device("cpu")
    watermarker._message = torch.zeros(1, 256, dtype=torch.long)
    return watermarker


def test_image_roundtrip_changes_pixels_and_keeps_format() -> None:
    original = _png_bytes()
    result = _watermarker_with_fake_model().watermark_image(original)

    with Image.open(io.BytesIO(result)) as image:
        assert image.format == "PNG"
        assert image.size == (32, 32)
        changed = np.asarray(image)

    with Image.open(io.BytesIO(original)) as image:
        before = np.asarray(image)

    assert not np.array_equal(before, changed)


def test_image_keeps_alpha() -> None:
    buffer = io.BytesIO()
    Image.new("RGBA", (16, 16), (20, 40, 80, 128)).save(buffer, format="PNG")

    result = _watermarker_with_fake_model().watermark_image(buffer.getvalue())

    with Image.open(io.BytesIO(result)) as image:
        assert "A" in image.getbands()
        assert image.getchannel("A").getpixel((0, 0)) == 128


@pytest.mark.integration
def test_real_videoseal_image_roundtrip() -> None:
    watermarker = VideoSealWatermarker(settings=Settings())
    yy, xx = np.mgrid[0:256, 0:256]
    array = np.stack([xx, yy, (xx + yy) // 2], axis=-1).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    original = buffer.getvalue()

    result = watermarker.watermark_image(original)

    with Image.open(io.BytesIO(result)) as image:
        assert image.size == (256, 256)
    assert sniff_media(result) == "image"

    decoded = np.asarray(Image.open(io.BytesIO(result)).convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(decoded).permute(2, 0, 1).unsqueeze(0)
    with torch.inference_mode():
        preds = watermarker._model.detect(tensor, is_video=False)["preds"]  # type: ignore[union-attr]
    recovered = preds[0, 1:] > 0
    assert int((recovered == watermarker._message.bool()).sum()) >= 190  # type: ignore[union-attr]


def _tiny_mp4() -> bytes:
    buffer = io.BytesIO()
    rate = 15
    with av.open(buffer, mode="w", format="mp4") as output:
        stream = output.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = 160, 120, "yuv420p"
        stream.options = {"crf": "10", "preset": "veryfast"}
        yy, xx = np.mgrid[0:120, 0:160]
        for index in range(10):
            array = np.stack(
                [(xx + index) % 256, (yy + index // 2) % 256, (xx + yy) % 256],
                axis=-1,
            ).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, rate)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)
    return buffer.getvalue()


@pytest.mark.integration
def test_real_videoseal_video_roundtrip() -> None:
    original = _tiny_mp4()
    result = VideoSealWatermarker(settings=Settings(video_chunk_size=16)).watermark_video(original)

    with av.open(io.BytesIO(result), mode="r") as container:
        assert [stream.type for stream in container.streams] == ["video"]
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])
    with av.open(io.BytesIO(original), mode="r") as container:
        source_frames = np.stack(
            [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        )

    assert frames.shape == source_frames.shape
    assert not np.array_equal(frames, source_frames)
