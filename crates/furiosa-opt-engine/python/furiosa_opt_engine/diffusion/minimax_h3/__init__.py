"""MiniMax H3 pipeline and its model-specific component API."""

from .. import _native
from .host import host_to_tensor
from .inputs import prepare_transformer, transformer_inputs

Pipeline = _native.H3Pipeline
GenerationOutput = _native.GenerationOutput
Component = _native.Component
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
    "Pipeline",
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
    "host_to_tensor",
    "prepare_transformer",
    "transformer_inputs",
]
