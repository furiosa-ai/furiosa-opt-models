"""CPU unit tests for `Media.embed_multimodal` across image, video, and audio inputs."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from vllm.compilation.wrapper import remove_bytecode_hooks

import furiosa_opt_engine as engine
from furiosa_opt_vllm import multimodal
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.multimodal import Media


@dataclass(frozen=True, slots=True)
class _FakeImage:
    pixels: torch.Tensor
    positions: list[list[int]]


@dataclass(frozen=True, slots=True)
class _FakeAudio:
    frames: torch.Tensor


class _FakeEncoder:
    def __init__(self) -> None:
        self.vision_calls: list[list[_FakeImage]] = []
        self.audio_calls: list[list[_FakeAudio]] = []

    def vision(self, images: list[_FakeImage]) -> list[torch.Tensor]:
        self.vision_calls.append(images)
        return [torch.zeros((len(images), 16), dtype=torch.bfloat16)]

    def audio(self, clips: list[_FakeAudio]) -> list[torch.Tensor]:
        self.audio_calls.append(clips)
        return [torch.zeros((len(clips), 16), dtype=torch.bfloat16)]


def _media(monkeypatch: pytest.MonkeyPatch) -> tuple[Media, _FakeEncoder]:
    encoder = _FakeEncoder()

    def _upload(_m: Media, rows: torch.Tensor) -> torch.Tensor:
        return rows

    monkeypatch.setattr(multimodal, "upload", _upload)
    monkeypatch.setattr(
        engine,
        "vision_language",
        SimpleNamespace(Image=_FakeImage, Audio=_FakeAudio),
    )
    media = Media(
        cast("engine.Encoder", cast("object", encoder)),
        cast("engine.Device", cast("object", None)),
    )
    return media, encoder


@pytest.mark.parametrize("wrapped", [False, True], ids=["tensor", "list"])
def test_embeds_image_dummy_patch(monkeypatch: pytest.MonkeyPatch, wrapped: bool) -> None:
    """Image width probe filters `-1` padding and uploads one BF16 valid patch."""
    media, encoder = _media(monkeypatch)
    pixels = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=torch.float32)
    positions = torch.tensor([[[-1, -1], [2, 3], [4, 5]]], dtype=torch.int64)
    kwargs: dict[str, object] = (
        {"pixel_values": [pixels], "pixel_position_ids": [positions]}
        if wrapped
        else {"pixel_values": pixels, "pixel_position_ids": positions}
    )

    outputs = media.embed_multimodal(**kwargs)

    assert len(outputs) == 1
    assert len(encoder.vision_calls) == 1
    (sent,) = encoder.vision_calls[0]
    assert sent.pixels.dtype == torch.bfloat16
    assert torch.equal(sent.pixels, torch.tensor([[3.0, 4.0]], dtype=torch.bfloat16))
    assert sent.positions == [[2, 3]]


def test_embeds_video_dummy_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Video width probe filters `-1` padding and uploads one BF16 valid patch."""
    media, encoder = _media(monkeypatch)
    pixels = torch.tensor([[[9.0, 8.0], [7.0, 6.0]]], dtype=torch.float32)
    positions = torch.tensor([[[-1, -1], [1, 0]]], dtype=torch.int64)

    outputs = media.embed_multimodal(
        pixel_values_videos=pixels, pixel_position_ids_videos=positions
    )

    assert len(outputs) == 1
    (sent,) = encoder.vision_calls[0]
    assert sent.pixels.dtype == torch.bfloat16
    assert torch.equal(sent.pixels, torch.tensor([[7.0, 6.0]], dtype=torch.bfloat16))
    assert sent.positions == [[1, 0]]


def test_embeds_audio_dummy_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio width probe slices the first flattened frame in BF16 without requiring a mask."""
    media, encoder = _media(monkeypatch)
    frames = torch.tensor([[[1.5, 2.5], [3.5, 4.5]]], dtype=torch.float32)

    outputs = media.embed_multimodal(input_features_padded=frames)

    assert len(outputs) == 1
    (sent,) = encoder.audio_calls[0]
    assert sent.frames.dtype == torch.bfloat16
    assert torch.equal(sent.frames, torch.tensor([[1.5, 2.5]], dtype=torch.bfloat16))


def test_rejects_unsupported_and_non_tensor_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown keys raise `NotImplementedError` and non-tensor values raise `ValueError`."""
    media, _ = _media(monkeypatch)
    with pytest.raises(NotImplementedError):
        _ = media.embed_multimodal(unknown_key=torch.zeros(1))
    with pytest.raises(ValueError, match="pixel_values"):
        _ = media.embed_multimodal(pixel_values=[], pixel_position_ids=torch.zeros((1, 2)))


def test_models_support_inproc_cleanup_weakref(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both `Decoder` and `Media` accept `weakref.ref` and vLLM's bytecode-hook cleanup."""
    from torch import nn

    from furiosa_opt_vllm.checkpoint import Location

    media, _ = _media(monkeypatch)
    decoder = Decoder(
        model=None,
        copy=None,
        checkpoint=cast("Location", cast("object", None)),
        options=cast("engine.LoadOptions", cast("object", None)),
        device=cast("engine.Device", cast("object", None)),
        vocabulary=32,
    )
    for model in (decoder, media):
        ref = weakref.ref(model)
        assert ref() is model
        remove_bytecode_hooks(cast("nn.Module", cast("object", model)))
