"""The diffusion pipeline SGLang serves with the engine, its parts named by what each one does."""

from __future__ import annotations

from typing import Final

from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig as PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams as Sampling
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.processor import VAEProcessor
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import (
    MiniMaxH3Pipeline as Pipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    release_metadata,
    resolved_plan,
)

# The Hub repositories that publish the checkpoint, the one commit and the released partition of it
# that the engine's components read, and the options of its AdaLN in SGLang.
REPOSITORIES: Final = ("MiniMaxAI/MiniMax-H3", "MiniMax/MiniMax-H3")
REVISION: Final = "42ed227ee7df40d41602854ae760620d6eb651fe"
PARTITION: Final = "fl2va"
ADALN: Final = ("minimax_h3_adaln_cache_path", "minimax_h3_adaln_online")

# The `model_index.json` field that marks a released partition, its parser, and a request's plan.
RELEASE: Final = "_minimax_h3"
Release = release_metadata.MiniMaxH3ReleaseMetadata
plan = resolved_plan.minimax_h3_plan_from_batch


def detect(model_path: str) -> bool:
    """Whether a local directory or pipeline class of this name holds the checkpoint."""
    normalized = model_path.lower().replace("-", "").replace("_", "")
    return "minimaxh3" in normalized and "vdn" not in normalized


__all__ = [
    "ADALN",
    "PARTITION",
    "RELEASE",
    "REPOSITORIES",
    "REVISION",
    "Pipeline",
    "PipelineConfig",
    "Release",
    "Sampling",
    "VAEProcessor",
    "detect",
    "plan",
]
