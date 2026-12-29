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

from .adapter import AudioDecoder, TextEncoder, Transformer, VideoDecoder
from .config import FuriosaMiniMaxH3PipelineConfig, configure_vaes, normalize_and_validate_options
from .inputs import CHIPS, FPS, FRAMES, HEIGHT, WIDTH

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req


def admit(batch: Req) -> None:
    """Refuse a request other than text to video in the one shape the engine compiles."""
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
        raise NotImplementedError("Furiosa MiniMax H3 task=t2va does not accept conditioning media")
    plan = resolved_plan.minimax_h3_plan_from_batch(batch)
    if plan is None:
        raise ValueError("Furiosa MiniMax H3 requires a resolved request plan")
    actual = tuple(plan.shape.get(name) for name in ("width", "height", "frame_count", "fps"))
    if actual != (WIDTH, HEIGHT, FRAMES, FPS):
        raise NotImplementedError(
            f"Furiosa MiniMax H3 requires {WIDTH}x{HEIGHT}, {FRAMES} frames at {FPS} FPS; "
            f"got width, height, frames, FPS={actual}"
        )


class Admission(PipelineStage):
    @override
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        admit(batch)
        return batch


class FuriosaMiniMaxH3Pipeline(MiniMaxH3Pipeline):
    """Native SGLang request stages with compute and device lifetime in the engine."""

    pipeline_name = "MiniMaxH3Pipeline"
    pipeline_config_cls = FuriosaMiniMaxH3PipelineConfig
    _model_index: dict[str, Any] | None = None

    def __init__(self, model_path: str, server_args: ServerArgs) -> None:
        import furiosa_opt_models as engine

        normalize_and_validate_options(server_args)
        self._placement = engine.Placement.visible(range(CHIPS), range(engine.Placement.PE_COUNT))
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
        import furiosa_opt_models as engine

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
        stored = engine.Diffusion(engine.Checkpoint.open(self.model_path))
        device = engine.Device(self._placement)
        owner = stored.to_device(device)
        audio = owner.audio()
        if audio is None:
            raise ValueError("Furiosa MiniMax H3 requires an audio decoder component")

        # The native loader adds the tokenizer and processor, and loads none of these again.
        modules = (loaded_modules or {}) | {
            "text_encoder": TextEncoder(owner.text(), device),
            "transformer": Transformer(owner.experts()["default"], device),
            "video_vae": VideoDecoder(owner.video(), device, processor=processor),
            "audio_vae": AudioDecoder(audio, device, sample_rate=32_000),
        }
        return super().load_modules(server_args, modules)

    @override
    def add_stage(
        self, stage: PipelineStage, stage_name: str | None = None
    ) -> FuriosaMiniMaxH3Pipeline:
        super().add_stage(stage, stage_name)
        if isinstance(stage, InputValidationStage):
            super().add_stage(Admission())
        return self
