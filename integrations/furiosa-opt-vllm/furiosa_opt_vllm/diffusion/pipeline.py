"""Compose the framework's pipeline over one engine owner on four RNGD chips."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Final, final

from torch import nn
from typing_extensions import override
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

import furiosa_opt_models as engine
from furiosa_opt_vllm.diffusion.adapter import Component, compose, construct

# The components the engine serves, by their `model_index.json` names, of the revision it reads.
COMPONENTS: Final = ("transformer", "text_encoder", "video_vae", "audio_vae")
REVISION: Final = "42ed227ee7df40d41602854ae760620d6eb651fe"


def build(*, od_config: OmniDiffusionConfig) -> nn.Module:
    """Check the load, construct architecture skeletons, then place one complete engine pipeline.

    One framework worker drives all four chips. The engine streams the text encoder beside
    resident denoiser/decoders; component views keep this same pipeline alive, and their adapters
    the device.
    """
    assert od_config.model is not None
    if od_config.model_class_name == "MiniMaxH3Pipeline":
        normalize_and_validate_options(od_config)
    path = directory(od_config)
    # Metadata suffices for registry selection and component-document checks.
    # Preserve the registry's refusal for other architectures before fetching weights.
    configs = engine.checkpoint.configs(path)
    stored = engine.Diffusion(engine.Checkpoint(configs, {}))
    if od_config.model_class_name != "MiniMaxH3Pipeline":
        raise NotImplementedError(f"{od_config.model_class_name}: the engine loads no pipeline")
    fetch(od_config, path)
    stored = engine.Diffusion(engine.Checkpoint(configs, engine.checkpoint.tensors(path)))
    served = [name for name in COMPONENTS if od_config.model_loaded.get(name, True)]
    registered = construct(od_config, path, served)
    device = engine.Device(
        engine.Placement.visible(range(stored.spec.chips), range(engine.Placement.PE_COUNT))
    )
    pipeline = stored.to_device(device)
    od_config.max_num_seqs = pipeline.spec.max_num_seqs
    available: dict[str, Component] = {
        "transformer": pipeline.experts()["default"],
        "text_encoder": pipeline.text(),
        "video_vae": pipeline.video(),
    }
    if (audio := pipeline.audio()) is not None:
        available["audio_vae"] = audio
    return compose(registered, {name: available[name] for name in served}, device)


def normalize_and_validate_options(od_config: OmniDiffusionConfig) -> None:
    """Pin the H3 revision and reject unsupported choices before fetching checkpoint weights."""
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
    """Resolve the framework's pipeline path using only remote JSON metadata.

    An H3 repository holds one pipeline a partition, which the task selects as the framework does.
    """
    from vllm_omni.model_executor.model_loader.weight_utils import (
        download_weights_from_hf_specific,
    )
    from vllm_omni.model_executor.models.minimax_h3.checkpoint import resolve_minimax_h3_partition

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
                # An index serves its shards alone, fetched once the engine admits the load.
                ignore_patterns=["*.safetensors.index.json"],
                require_all=True,
            )
        )
    if od_config.model_class_name != "MiniMaxH3Pipeline":
        return path
    # The framework's path resolver keeps the root, which also holds a modular pipeline.
    partitions = {"fl2va": "FL2VA", "ref2va": "Ref2VA"}
    selected = resolve_minimax_h3_partition(str(path), od_config.task_type, auto_partition="fl2va")
    root = path.parent if path.name in partitions.values() else path
    return root / partitions[selected]


def fetch(od_config: OmniDiffusionConfig, path: Path) -> None:
    """Fetch the validated remote partition at its already resolved Hub commit."""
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


@final
class Runner(DiffusionModelRunner):
    """The diffusion runner that loads its pipeline through `build`."""

    @override
    def load_model(
        self,
        memory_pool_context_fn: Callable[..., AbstractContextManager[object]] | None = None,
        load_format: str = "default",
        custom_pipeline_name: str | None = None,
    ) -> None:
        if load_format != "default" or custom_pipeline_name is not None:
            raise ValueError(
                "a pipeline loads through the engine, without a load format or custom pipeline"
            )
        # The loader calls a custom pipeline with `od_config` alone, so `build` loads the engine.
        super().load_model(
            memory_pool_context_fn, "custom_pipeline", f"{build.__module__}.{build.__qualname__}"
        )
        if self.od_config.cache_backend == "tea_cache":
            from furiosa_opt_vllm.diffusion.teacache import adopt

            assert isinstance(self.pipeline, nn.Module)
            adopt(self.pipeline)
