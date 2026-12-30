"""vLLM-Omni platform configuration for host tensors and engine model calls."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, final

import psutil
import torch
from typing_extensions import override
from vllm.platforms.cpu import CpuPlatform
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum

from furiosa_opt_vllm import bindings
from furiosa_opt_vllm.decoder.config import Contract, refuse
from furiosa_opt_vllm.platform import FuriosaPlatform

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

REVISION: Final = "42ed227ee7df40d41602854ae760620d6eb651fe"


@final
class Platform(OmniPlatform, CpuPlatform):
    _omni_enum = OmniPlatformEnum.OOT

    @classmethod
    @override
    def get_default_stage_config_path(cls) -> str:
        return "vllm_omni/deploy"

    @classmethod
    @override
    def get_diffusion_model_runner_cls(cls) -> str:
        return "furiosa_opt_vllm.diffusion.runner.Runner"

    @classmethod
    @override
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        return torch.device("cpu")

    @classmethod
    @override
    def get_device_count(cls) -> int:
        return 1

    @classmethod
    @override
    def get_current_memory_usage(cls, device: torch.device | str | int | None = None) -> int:
        return FuriosaPlatform.get_current_memory_usage(device)

    @classmethod
    @override
    def get_device_version(cls) -> str | None:
        return None

    @classmethod
    @override
    def synchronize(cls) -> None:
        pass

    # Torch executes on CPU, whose allocator has no device reservation counters or cache.
    @classmethod
    def reset_peak_memory_stats(cls) -> None:
        pass

    @classmethod
    def empty_cache(cls) -> None:
        pass

    @classmethod
    def max_memory_reserved(cls) -> int:
        return 0

    @classmethod
    def max_memory_allocated(cls) -> int:
        return 0

    @classmethod
    @override
    def get_device_memory(cls, device: torch.device | None = None) -> tuple[int, int]:
        memory = psutil.virtual_memory()
        return memory.available, memory.total

    @classmethod
    @override
    def get_free_memory(cls, device: torch.device | None = None) -> int:
        return cls.get_device_memory(device)[0]

    @classmethod
    @override
    def supports_torch_inductor(cls) -> bool:
        return False

    @classmethod
    @override
    def get_diffusion_attn_backend_cls(
        cls, selected_backend: str | None, head_size: int, allow_trtllm_default: bool = False
    ) -> str:
        return "vllm_omni.diffusion.attention.backends.sdpa.SDPABackend"


def offloads(config: OmniDiffusionConfig) -> bool:
    """Whether vLLM-Omni would move weights between the host and the device."""
    from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload

    return resolve_offload(config).strategy is not OffloadStrategy.NONE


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
        lambda c: not offloads(c),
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
    from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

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
    from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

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
