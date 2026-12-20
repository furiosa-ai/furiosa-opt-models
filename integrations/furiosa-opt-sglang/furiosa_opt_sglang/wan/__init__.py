"""Register the Wan T2V profiles in SGLang's native Diffusion registry."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sglang.multimodal_gen.configs.sample.wan import (
    Wan2_2_T2V_A14B_SamplingParam,
    WanT2V_14B_SamplingParams,
)
from sglang.multimodal_gen.registry import register_pipeline

from furiosa_opt_engine.diffusion import WanPipeline as Pipeline
from furiosa_opt_engine.diffusion import wan_sampling

from .config import FuriosaWanPipelineConfig
from .pipeline import FuriosaWanPipeline

__all__ = ["FuriosaWanPipeline", "FuriosaWanPipelineConfig", "register"]

_SIZE = Pipeline.output_size
_FRAMES = Pipeline.frames
_WAN21 = wan_sampling(None)
_WAN22 = wan_sampling(0.875)


class _Warmup:
    def prepare_synthetic_warmup_request_for_queue(self, req: Any, server_args: Any) -> None:
        del server_args
        req.width, req.height = _SIZE
        req.num_frames = _FRAMES[0]


@dataclass
class _Wan21Sampling(_Warmup, WanT2V_14B_SamplingParams):
    width: int = _SIZE[0]
    height: int = _SIZE[1]
    num_inference_steps: int = _WAN21.steps
    guidance_scale: float = _WAN21.guidance
    supported_resolutions: list[tuple[int, int]] | None = field(default_factory=lambda: [_SIZE])


@dataclass
class _Wan22Sampling(_Warmup, Wan2_2_T2V_A14B_SamplingParam):
    width: int = _SIZE[0]
    height: int = _SIZE[1]
    num_inference_steps: int = _WAN22.steps
    guidance_scale: float = _WAN22.guidance
    guidance_scale_2: float | None = _WAN22.guidance_2
    supported_resolutions: list[tuple[int, int]] | None = field(default_factory=lambda: [_SIZE])


def _is_wan(model_path: str, *, dual: bool) -> bool:
    index = Path(model_path) / "model_index.json"
    if index.is_file():
        document = json.loads(index.read_bytes())
        return (
            document.get("_class_name") == "WanPipeline"
            and bool(document.get("transformer_2")) == dual
        )
    normalized = model_path.lower().replace("_", "-")
    return ("wan2.2-t2v-a14b" if dual else "wan2.1-t2v-14b") in normalized


def _is_wan21(model_path: str) -> bool:
    return _is_wan(model_path, dual=False)


def _is_wan22(model_path: str) -> bool:
    return _is_wan(model_path, dual=True)


def register() -> None:
    """Keep model selection in SGLang and all checkpoint validation in opt-engine."""
    for params, path, detector in (
        (_Wan21Sampling, "Wan-AI/Wan2.1-T2V-14B-Diffusers", _is_wan21),
        (_Wan22Sampling, "Wan-AI/Wan2.2-T2V-A14B-Diffusers", _is_wan22),
    ):
        register_pipeline(
            FuriosaWanPipeline,
            sampling_param_cls=params,
            pipeline_config_cls=FuriosaWanPipelineConfig,
            hf_model_paths=[path],
            model_detectors=[detector],
            overwrite=True,
        )


register()
