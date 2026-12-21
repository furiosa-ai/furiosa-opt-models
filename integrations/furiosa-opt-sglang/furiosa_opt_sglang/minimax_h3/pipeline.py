"""Admit H3 requests and assemble native SGLang stages over an engine-owned pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import MiniMaxH3Pipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages import InputValidationStage, PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    release_metadata,
    resolved_plan,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from torch import nn
from typing_extensions import override

from .config import FuriosaMiniMaxH3PipelineConfig, configure_vaes, normalize_and_validate_options
from .modules import (
    _AudioDecoderModule,
    _TextEncoderModule,
    _TransformerModule,
    _VideoDecoderModule,
)

if TYPE_CHECKING:
    import furiosa_opt_engine as engine


class _T2VAProfileStage(PipelineStage):
    """Admit only the FL2VA text-only request shape served by this profile."""

    def forward(self, batch: Any, server_args: ServerArgs) -> Any:
        del server_args
        params = batch.sampling_params
        if params.task != "t2va":
            raise NotImplementedError(
                f"Furiosa MiniMax H3 currently serves only task=t2va; got {params.task!r}"
            )
        if params.num_outputs_per_prompt != 1:
            raise ValueError("Furiosa MiniMax H3 supports one output per prompt")
        if params.quality == "high":
            raise NotImplementedError("Furiosa MiniMax H3 does not support quality='high'")
        if params.enable_cache_dit or params.enable_spectrum:
            raise NotImplementedError(
                "Furiosa MiniMax H3 does not support SGLang Cache-DiT or Spectrum"
            )
        if params.conditions:
            raise NotImplementedError(
                "Furiosa MiniMax H3 task=t2va does not accept conditioning media"
            )
        plan = resolved_plan.minimax_h3_plan_from_batch(batch)
        if plan is None:
            raise ValueError("Furiosa MiniMax H3 requires a resolved request plan")
        shape = plan.shape
        actual = tuple(shape.get(name) for name in ("width", "height", "frame_count", "fps"))
        if actual != (1344, 768, 124, 24):
            raise NotImplementedError(
                "Furiosa MiniMax H3 requires 1344x768, 124 frames at 24 FPS; "
                f"got width, height, frames, FPS={actual}"
            )
        return batch


class FuriosaMiniMaxH3Pipeline(MiniMaxH3Pipeline):
    """Native SGLang request stages with compute and device lifetime in opt-engine."""

    pipeline_name = "MiniMaxH3Pipeline"
    pipeline_config_cls = FuriosaMiniMaxH3PipelineConfig
    _model_index: dict[str, Any] | None = None
    _engine_pipeline: engine.minimax_h3.Pipeline | None = None

    def __init__(self, model_path: str, server_args: ServerArgs) -> None:
        import furiosa_opt_engine as engine

        self._model_index = None
        self._engine_pipeline = None
        normalize_and_validate_options(server_args)
        self._placement = engine.Placement.visible(
            range(engine.minimax_h3.Pipeline.chips), range(8)
        )
        super().__init__(model_path, server_args)

    @override
    def _load_config(self) -> dict[str, Any]:
        if self._model_index is None:
            from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
                maybe_download_model,
                verify_model_config_and_directory,
            )

            # A modular repository also has an index; only the release marker selects a profile.
            index = Path(self.model_path) / "model_index.json"
            release = json.loads(index.read_text()).get("_minimax_h3") if index.is_file() else None
            subfolder = None if isinstance(release, dict) else self.default_model_subfolder
            # H3's video VAE weights live under source_path. The engine validates that
            # weight tree; SGLang's flat component-weight glob is not this profile's layout.
            model_root = maybe_download_model(
                self.model_path,
                allow_patterns=[f"{subfolder}/**"] if subfolder else None,
                revision=self.server_args.revision,
                force_diffusers_model=False,
            )
            self.model_path = str(Path(model_root) / subfolder) if subfolder else model_root
            model_index = verify_model_config_and_directory(self.model_path)
            self.release_metadata = release_metadata.MiniMaxH3ReleaseMetadata.from_model_index(
                model_index
            )
            self._model_index = model_index.copy()
        return self._model_index.copy()

    @override
    def load_modules(
        self, server_args: ServerArgs, loaded_modules: dict[str, nn.Module] | None = None
    ) -> dict[str, Any]:
        import furiosa_opt_engine as engine

        self._load_config()
        metadata = self.release_metadata
        if metadata.partition != "fl2va":
            raise ValueError(
                "Furiosa MiniMax H3 loads only the FL2VA partition; "
                f"checkpoint declares {metadata.partition!r}"
            )
        processor = configure_vaes(self, server_args)
        if (
            server_args.pipeline_config.output_audio_sample_rate != 32_000
            or server_args.pipeline_config.output_audio_channels != 2
            or server_args.pipeline_config.audio_vae_config.arch_config.sample_rate != 32_000
        ):
            raise ValueError("Furiosa MiniMax H3 requires stereo audio at 32 kHz")
        profile = engine.minimax_h3.Pipeline
        owner = profile.load(engine.Checkpoint(self.model_path), engine.Device(self._placement))
        if not isinstance(owner, profile):
            raise TypeError(f"engine loaded {type(owner).__name__}, expected MiniMax H3 pipeline")
        self._engine_pipeline = owner

        modules = dict(loaded_modules or {})
        modules.update(
            {
                "text_encoder": _TextEncoderModule(owner.text_encoder),
                "transformer": _TransformerModule(owner.transformer),
                "video_vae": _VideoDecoderModule(
                    owner.video_vae,
                    processor=processor,
                ),
                "audio_vae": _AudioDecoderModule(
                    owner.audio_vae,
                    sample_rate=32_000,
                ),
            }
        )
        # The native loader still loads the small tokenizer and processor modules; the four
        # compute modules above are already owned by the engine and are never weight-loaded twice.
        return super().load_modules(server_args, modules)

    @override
    def add_stage(
        self, stage: PipelineStage, stage_name: str | None = None
    ) -> FuriosaMiniMaxH3Pipeline:
        super().add_stage(stage, stage_name)
        if isinstance(stage, InputValidationStage):
            super().add_stage(_T2VAProfileStage())
        return self
