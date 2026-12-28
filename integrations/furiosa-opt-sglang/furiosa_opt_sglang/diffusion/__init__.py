"""SGLang external registration entry point for the MiniMax H3 profile."""

from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.registry import register_pipeline

from .config import FuriosaMiniMaxH3PipelineConfig
from .pipeline import FuriosaMiniMaxH3Pipeline

__all__ = ["FuriosaMiniMaxH3Pipeline", "FuriosaMiniMaxH3PipelineConfig", "register"]


def _is_minimax_h3(model_path: str) -> bool:
    normalized = model_path.lower().replace("-", "").replace("_", "")
    return "minimaxh3" in normalized and "vdn" not in normalized


def register() -> None:
    """Register the model ID in the SGLang native Diffusion registry."""
    register_pipeline(
        FuriosaMiniMaxH3Pipeline,
        sampling_param_cls=MiniMaxH3SamplingParams,
        pipeline_config_cls=FuriosaMiniMaxH3PipelineConfig,
        hf_model_paths=["MiniMaxAI/MiniMax-H3", "MiniMax/MiniMax-H3"],
        model_detectors=[_is_minimax_h3],
        overwrite=True,
    )


# SGLang imports external pipeline packages for their registration side effect.
register()
