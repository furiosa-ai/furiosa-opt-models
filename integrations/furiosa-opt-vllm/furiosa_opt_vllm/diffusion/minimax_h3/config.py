"""Checkpoint selection and vLLM-Omni profile checks for MiniMax H3."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

REVISION: Final = "42ed227ee7df40d41602854ae760620d6eb651fe"


def verify(od_config: OmniDiffusionConfig) -> None:
    from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload

    if od_config.revision not in (None, REVISION):
        raise NotImplementedError(f"H3 requires revision={REVISION}")
    od_config.revision = REVISION
    if od_config.parallel_config.world_size != 1:
        raise NotImplementedError("one Omni worker drives the H3 pipeline's four RNGD chips")
    if od_config.enable_sleep_mode:
        raise NotImplementedError("H3 pipeline sleep/wake is not implemented")
    if resolve_offload(od_config).strategy is not OffloadStrategy.NONE:
        raise NotImplementedError(
            "the H3 engine owns encoder streaming and resident decoder weights"
        )
    if od_config.quantization_config is not None or od_config.lora_path:
        raise NotImplementedError("H3 loads its checkpoint precision without LoRA adapters")
    if od_config.cache_backend not in (None, "none", "tea_cache"):
        raise NotImplementedError(
            f"H3 cache backend {od_config.cache_backend!r} is not implemented"
        )
    if not od_config.enforce_eager:
        raise NotImplementedError("the H3 engine requires enforce_eager=True")


def directory(od_config: OmniDiffusionConfig) -> Path:
    from vllm_omni.model_executor.model_loader.weight_utils import (
        download_weights_from_hf_specific,
    )
    from vllm_omni.model_executor.models.minimax_h3.checkpoint import (
        resolve_minimax_h3_partition,
    )

    if od_config.model is None:
        raise ValueError("a pipeline checkpoint is required")
    path = Path(od_config.model)
    if not path.is_dir():
        path = Path(
            download_weights_from_hf_specific(
                od_config.model,
                None,
                ["*.json"],
                od_config.revision,
                ignore_patterns=["*.safetensors.index.json"],
                require_all=True,
            )
        )
    partitions = {"fl2va": "FL2VA", "ref2va": "Ref2VA"}
    selected = resolve_minimax_h3_partition(str(path), od_config.task_type, auto_partition="fl2va")
    root = path.parent if path.name in partitions.values() else path
    return root / partitions[selected]


def fetch(od_config: OmniDiffusionConfig, path: Path) -> None:
    from vllm_omni.model_executor.model_loader.weight_utils import (
        download_weights_from_hf_specific,
    )

    assert od_config.model is not None
    if Path(od_config.model).is_dir():
        return
    snapshot = next(parent for parent in (path, *path.parents) if parent.parent.name == "snapshots")
    relative = path.relative_to(snapshot)
    _ = download_weights_from_hf_specific(
        od_config.model,
        None,
        [f"{relative}/**" if relative.parts else "**"],
        snapshot.name,
        require_all=True,
    )
