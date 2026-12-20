"""Compose the framework's pipeline over one engine owner on four RNGD chips."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING, Any, cast, final

from torch import nn
from typing_extensions import override
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

from .components import construct
from .generation import PipelineAdapter

if TYPE_CHECKING:
    import furiosa_opt_engine as engine


def build(*, od_config: OmniDiffusionConfig) -> nn.Module:
    """Place one engine pipeline for the lifetime of the Omni worker."""
    import furiosa_opt_engine as engine

    assert od_config.model is not None
    if od_config.model_class_name == "MiniMaxH3Pipeline":
        normalize_and_validate_options(od_config, None)
    path = directory(od_config)
    remote = not Path(od_config.model).is_dir()
    pipelines = {"MiniMaxH3Pipeline", "WanPipeline"}
    supported = od_config.model_class_name in pipelines
    # Check Omni's choice against the checkpoint before fetching shards or opening a device.
    index = path / "model_index.json"
    boundary_ratio = None
    if supported and index.is_file():
        document = json.loads(index.read_bytes())
        declared = document.get("_class_name") if isinstance(document, dict) else None
        if declared in pipelines and declared != od_config.model_class_name:
            raise ValueError(
                f"Omni selected {od_config.model_class_name} for a {declared} checkpoint"
            )
        if declared == "WanPipeline":
            # Both Wan checkpoints share a class. Only the index identifies the
            # sampling profile before the engine checks all component documents.
            boundary_ratio = document.get("boundary_ratio")
    if remote and supported:
        normalize_and_validate_options(od_config, boundary_ratio)
    wan = od_config.model_class_name == "WanPipeline"
    # Preserve the registry's refusal for other architectures before fetching weights.
    profile = (
        engine.diffusion.Model.wan(boundary_ratio) if wan else engine.diffusion.Model.H3
    ).profile
    check = engine.diffusion.Pipeline.check
    context = configured(path) if remote else nullcontext(engine.Checkpoint(path))
    with context as checkpoint:
        check(checkpoint)
    if not supported:
        raise NotImplementedError(f"{od_config.model_class_name}: the engine loads no pipeline")
    if remote:
        fetch(od_config, path)
        checkpoint = engine.Checkpoint(path)
    else:
        normalize_and_validate_options(od_config, boundary_ratio)
    if wan:
        from transformers import T5Tokenizer

        from .wan import WanPipeline

        # Transformers 5 exposes T5TokenizerFast as T5Tokenizer.
        tokenizer = T5Tokenizer.from_pretrained(
            path / "tokenizer", local_files_only=True, truncation_side="right"
        )
        device = engine.Device(engine.Placement.visible(range(profile.chips), range(8)))
        pipeline = engine.diffusion.Pipeline.load(checkpoint, device)
        od_config.max_num_seqs = pipeline.max_num_seqs
        return WanPipeline(pipeline, tokenizer)

    served = [
        name
        for name in cast(engine.diffusion.H3Profile, profile).names
        if od_config.model_loaded.get(name, True)
    ]
    registered = construct(od_config, path, served)
    device = engine.Device(engine.Placement.visible(range(profile.chips), range(8)))
    pipeline = engine.diffusion.Pipeline.load(checkpoint, device)
    od_config.max_num_seqs = pipeline.max_num_seqs
    from .h3 import H3Pipeline

    return H3Pipeline(pipeline, registered, od_config)


def normalize_and_validate_options(
    od_config: OmniDiffusionConfig, boundary_ratio: float | None
) -> None:
    """Pin the H3 revision and reject unsupported choices before fetching checkpoint weights."""
    import furiosa_opt_engine as engine

    wan = od_config.model_class_name == "WanPipeline"
    name = "Wan" if wan else "H3"
    if not wan:
        if od_config.streaming_output:
            raise NotImplementedError(
                "H3 step execution does not support progressive streaming output"
            )
        if od_config.step_execution:
            if od_config.max_num_seqs != 1:
                raise NotImplementedError("H3 step execution requires max_num_seqs=1")
            if od_config.cache_backend not in (None, "none"):
                raise NotImplementedError(
                    "native Omni step execution does not support cache_backend"
                )
        revision = cast(engine.diffusion.H3Profile, engine.diffusion.Model.H3.profile).revision
        if od_config.revision not in (None, revision):
            raise NotImplementedError(f"H3 requires revision={revision}")
        od_config.revision = revision
    if od_config.parallel_config.world_size != 1:
        raise NotImplementedError(f"one Omni worker drives the {name} pipeline's four RNGD chips")
    if od_config.enable_sleep_mode:
        raise NotImplementedError(f"{name} pipeline sleep/wake is not implemented")
    if resolve_offload(od_config).strategy is not OffloadStrategy.NONE:
        if wan:
            raise NotImplementedError("the Wan engine owns weight placement without offloading")
        raise NotImplementedError(
            "the H3 engine owns encoder streaming and resident decoder weights"
        )
    if od_config.quantization_config is not None or od_config.lora_path:
        raise NotImplementedError(f"{name} loads its checkpoint precision without LoRA adapters")
    caches = (None, "none") if wan else (None, "none", "tea_cache")
    if od_config.cache_backend not in caches:
        raise NotImplementedError(
            f"{name} cache backend {od_config.cache_backend!r} is not implemented"
        )
    if not od_config.enforce_eager:
        raise NotImplementedError(f"the {name} engine requires enforce_eager=True")
    if wan:
        from .wan import validate_config

        validate_config(od_config, boundary_ratio)


def directory(od_config: OmniDiffusionConfig) -> Path:
    """Resolve the framework's pipeline path using only remote JSON metadata.

    Run path resolvers against the local snapshot so they select the same partition without
    fetching component weights themselves. Nested configs and sidecars retain their paths.
    """
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType
    from vllm_omni.diffusion.registry import DiffusionModelRegistry
    from vllm_omni.model_executor.model_loader.weight_utils import (
        download_weights_from_hf_specific,
    )

    if od_config.model is None:
        raise ValueError("a pipeline checkpoint is required")
    classes = DiffusionModelRegistry.models
    served = classes.get(od_config.model_class_name or "")
    resolvers = {
        stage.model_path_resolver
        for pipeline in OMNI_PIPELINES.values()
        if isinstance(pipeline, PipelineConfig)
        for stage in pipeline.stages
        if stage.execution_type == StageExecutionType.DIFFUSION
        and served is not None
        and classes.get(stage.model_arch or "") == served
        and stage.model_path_resolver is not None
    }
    resolve: Callable[[str, str | None, str | None], str] | None = None
    match sorted(resolvers):
        case []:
            pass
        case [qualname]:
            resolve = resolve_obj_by_qualname(qualname)
        case several:
            raise ValueError(f"{od_config.model_class_name}: several path resolvers {several}")
    path = Path(od_config.model)
    if not path.is_dir():
        path = Path(
            download_weights_from_hf_specific(
                od_config.model,
                None,
                ["*.json"],
                od_config.revision,
                # An index makes Checkpoint open its shards, which are not fetched yet.
                ignore_patterns=["*.safetensors.index.json"],
                require_all=True,
            )
        )
    return (
        Path(resolve(str(path), od_config.revision, od_config.task_type))
        if resolve is not None
        else path
    )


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


@contextmanager
def configured(path: Path) -> Generator[engine.Checkpoint, None, None]:
    """The pipeline's JSON configuration, isolated from any cached weight files or indexes."""
    import furiosa_opt_engine as engine

    with tempfile.TemporaryDirectory() as temporary:
        metadata = Path(temporary)
        for document in path.rglob("*.json"):
            if not document.is_file() or document.name.endswith(".safetensors.index.json"):
                continue
            target = metadata / document.relative_to(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            _ = copyfile(document, target)
        yield engine.Checkpoint(metadata)


@final
class Runner(DiffusionModelRunner):
    """The diffusion runner that loads its pipeline through `build`."""

    @override
    def _cleanup_finished_step_requests(self, scheduler_output: Any) -> None:
        # The native InputBatch can still retain a cancelled state after state_cache removal.
        for request_id in scheduler_output.finished_req_ids:
            state = self.state_cache.get(request_id)
            if state is not None and isinstance(self.pipeline, PipelineAdapter):
                self.pipeline.cancel_request(state)
        super()._cleanup_finished_step_requests(scheduler_output)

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
        # Rust owns H3 TeaCache; leave native runner cache injection disabled while loading.
        requested = self.od_config.cache_backend
        engine_cache = (
            self.od_config.model_class_name == "MiniMaxH3Pipeline" and requested == "tea_cache"
        )
        if engine_cache:
            self.od_config.cache_backend = None
        try:
            super().load_model(
                memory_pool_context_fn,
                "custom_pipeline",
                f"{build.__module__}.{build.__qualname__}",
            )
        finally:
            self.od_config.cache_backend = requested
