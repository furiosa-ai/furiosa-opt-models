"""Diffusion pipelines and framework-neutral adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

from .._native import _diffusion as _native

H3Pipeline = _native.H3Pipeline
WanPipeline = _native.WanPipeline
Component = _native.Component
GenerationOutput = _native.GenerationOutput
Transformer = _native.Transformer
TextEncoder = _native.TextEncoder
VideoDecoder = _native.VideoDecoder
AudioDecoder = _native.AudioDecoder
PreparedStep = _native.PreparedStep
Output = _native.Output
PreparedText = _native.PreparedText
Encoded = _native.Encoded
PreparedAudio = _native.PreparedAudio
AudioOutput = _native.AudioOutput
PreparedVideo = _native.PreparedVideo
VideoDecoding = _native.VideoDecoding
normalize_metadata = _native.normalize_metadata

__all__ = [
    "H3Pipeline",
    "WanPipeline",
    "Component",
    "GenerationOutput",
    "Transformer",
    "TextEncoder",
    "VideoDecoder",
    "AudioDecoder",
    "PreparedStep",
    "Output",
    "PreparedText",
    "Encoded",
    "PreparedAudio",
    "AudioOutput",
    "PreparedVideo",
    "VideoDecoding",
    "normalize_metadata",
    "WanSampling",
    "wan_sampling",
]


@final
@dataclass(frozen=True)
class WanSampling:
    """Compiled Wan defaults that native adapters need before loading a device.

    H3's shifts come from its checked checkpoint and its solver is chosen per request,
    so it has no equivalent checkpoint-independent sampling defaults.
    """

    steps: int
    flow_shift: float
    guidance: float
    guidance_2: float | None
    boundary_ratio: float | None


def wan_sampling(boundary_ratio: float | None) -> WanSampling:
    """Read the compiled Wan sampling policy without opening a device."""
    return WanSampling(*WanPipeline.sampling(boundary_ratio), boundary_ratio)
