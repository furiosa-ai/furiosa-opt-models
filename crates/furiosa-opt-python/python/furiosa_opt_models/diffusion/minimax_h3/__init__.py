"""Shared Python boundary for the MiniMax H3 engine profile."""

from .host import host_to_tensor
from .inputs import prepare_transformer, transformer_inputs

CHIPS = 4
COMPONENTS = ("transformer", "text_encoder", "video_vae", "audio_vae")
REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"

__all__ = [
    "CHIPS",
    "COMPONENTS",
    "REVISION",
    "host_to_tensor",
    "prepare_transformer",
    "transformer_inputs",
]
