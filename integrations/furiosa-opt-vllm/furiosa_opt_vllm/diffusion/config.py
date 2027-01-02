"""The vLLM-Omni options a pipeline serves, and where its checkpoint is."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self, final

from typing_extensions import override
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

import furiosa_opt_models as engine
from furiosa_opt_vllm import bindings
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.config import Contract, refuse

if TYPE_CHECKING:
    from pydantic import JsonValue
    from vllm_omni.diffusion.data import OmniDiffusionConfig


def verify(config: OmniDiffusionConfig) -> None:
    """Pin the served revision in `config`, and refuse the options a pipeline would ignore."""
    refuse(SERVED, config)
    config.revision = bindings.REVISION


SERVED: Final[tuple[Contract[OmniDiffusionConfig], ...]] = (
    Contract(
        "revision",
        lambda c: c.revision in (None, bindings.REVISION),
        f"requires revision={bindings.REVISION}",
    ),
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


@final
@dataclass(slots=True)
class Pipeline(Source):
    """A pipeline's checkpoint: the configs and weights of its components, each in a folder. A
    repository may hold one pipeline for each group of tasks, of which `task` selects one."""

    # vLLM-Omni's class of the pipeline.
    name: str | None = None
    task: str | None = None

    @classmethod
    def served(cls, config: OmniDiffusionConfig) -> Self:
        """The checkpoint of the pipeline `config` names."""
        if config.model is None:
            raise ValueError("a pipeline checkpoint is required")
        return cls(
            config.model, config.revision, {}, name=config.model_class_name, task=config.task_type
        )

    def directory(self) -> Path:
        """The folder of the pipeline's components, downloading their configs until `open` pins
        it."""
        if self.pinned is not None:
            return self.pinned[0]
        root = Path(self.model)
        if not root.is_dir():
            root = Path(
                download_weights_from_hf_specific(
                    self.model,
                    None,
                    ["*.json"],
                    self.revision,
                    ignore_patterns=["*.safetensors.index.json"],
                    require_all=True,
                )
            )
            # The weights follow from the commit of these configs, wherever a branch moves.
            self.revision = root.name
        return bindings.partition(root, self.task) if self.name == bindings.PIPELINE else root

    @override
    def _configs(self) -> dict[str, JsonValue]:
        return engine.checkpoint.configs(self.directory())

    @override
    def _fetch(self) -> tuple[Path, dict[str, JsonValue]]:
        directory = self.directory()
        if not Path(self.model).is_dir():
            whole = directory.name == self.revision
            _ = download_weights_from_hf_specific(
                self.model,
                None,
                ["**" if whole else f"{directory.name}/**"],
                self.revision,
                require_all=True,
            )
        return directory.resolve(), engine.checkpoint.configs(directory)
