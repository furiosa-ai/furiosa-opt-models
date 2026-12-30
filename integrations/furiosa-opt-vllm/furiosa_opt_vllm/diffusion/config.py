"""The vLLM-Omni options a pipeline serves, and where its checkpoint is."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

from furiosa_opt_vllm import bindings
from furiosa_opt_vllm.config import Contract, refuse

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

REVISION: Final = "42ed227ee7df40d41602854ae760620d6eb651fe"


SERVED: Final[tuple[Contract[OmniDiffusionConfig], ...]] = (
    Contract("revision", lambda c: c.revision in (None, REVISION), f"requires revision={REVISION}"),
    Contract(
        "parallel_config",
        lambda c: c.parallel_config.world_size == 1,
        "drives every chip of a pipeline from one Omni worker",
    ),
    Contract(
        "enable_sleep_mode", lambda c: not c.enable_sleep_mode, "serves no pipeline in sleep mode"
    ),
    Contract(
        "diffusion_offload_config",
        lambda c: resolve_offload(c).strategy is OffloadStrategy.NONE,
        "streams the text encoder itself and keeps every other weight on the device",
    ),
    Contract(
        "quantization_config",
        lambda c: c.quantization_config is None,
        "loads a pipeline in its checkpoint's precision",
    ),
    Contract("lora_path", lambda c: not c.lora_path, "applies no LoRA to a pipeline"),
    Contract(
        "cache_backend",
        lambda c: c.cache_backend in (None, "none", "tea_cache"),
        "caches denoising steps only with cache_backend=tea_cache",
    ),
    Contract("enforce_eager", lambda c: c.enforce_eager, "requires enforce_eager=True"),
)


def verify(config: OmniDiffusionConfig) -> None:
    """Pin the served revision in `config`, and refuse the options a pipeline would ignore."""
    refuse(SERVED, config)
    config.revision = REVISION


def directory(od_config: OmniDiffusionConfig) -> Path:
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
    if od_config.model_class_name != bindings.PIPELINE:
        return path
    partitions = {"fl2va": "FL2VA", "ref2va": "Ref2VA"}
    selected = bindings.partition(str(path), od_config.task_type)
    root = path.parent if path.name in partitions.values() else path
    return root / partitions[selected]


def fetch(od_config: OmniDiffusionConfig, path: Path) -> None:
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
