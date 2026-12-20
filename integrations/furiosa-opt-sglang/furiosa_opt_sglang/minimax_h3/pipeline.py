"""Admit H3 requests and assemble native SGLang stages over an engine-owned pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import MiniMaxH3Pipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages import InputValidationStage, PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    constants,
    presentation,
    release_metadata,
    resolved_plan,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from torch import nn
from typing_extensions import override

from .config import FuriosaMiniMaxH3PipelineConfig, configure_vaes, normalize_and_validate_options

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


class _GenerationStage(PipelineStage):
    """Map the native presentation and independent RNG streams to Rust execution."""

    def __init__(self, owner: engine.diffusion.Pipeline, tokenizer: object) -> None:
        super().__init__()
        self.owner = owner
        self.profile = cast("engine.diffusion.H3Profile", owner.profile)
        self.tokenizer = tokenizer

    def forward(self, batch: Any, server_args: ServerArgs) -> Any:
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch

        import furiosa_opt_engine as engine

        plan = resolved_plan.minimax_h3_plan_from_batch(batch)
        if plan is None:
            raise ValueError("Furiosa H3 requires a native resolved request plan")
        seed = plan.seed if plan.seed is not None else batch.seed
        if type(seed) is not int:
            raise ValueError("Furiosa H3 requires one native integer seed")
        # Native rich conditioning is one value: preserve both hidden rows and their role tags.
        encoded = batch.extra.get(constants.MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY)
        positive = encoded.get("positive") if isinstance(encoded, dict) else None
        text_input: dict[str, Any] = {}
        if encoded is not None and not isinstance(positive, dict):
            raise ValueError("Furiosa H3 encoded text requires positive conditioning")
        if isinstance(positive, dict):
            hidden = positive.get("hidden_states")
            tags = positive.get("text_token_tags")
            if not isinstance(hidden, torch.Tensor) or not isinstance(tags, torch.Tensor):
                raise ValueError("Furiosa H3 encoded text requires hidden states and token tags")
            text_input = {
                "encoded_prompt": engine.HostTensor.from_dlpack(hidden.detach().cpu()),
                "token_tags": tags.detach().cpu().tolist(),
            }
        else:
            ids = presentation.minimax_h3_text_only_ids(self.tokenizer, plan.prompt)
            text_input = {"tokens": ids.tolist()}
        video_noise, audio_noise = seeded_noise(self.profile.noise_shapes, seed)
        with self.progress_bar(total=batch.num_inference_steps, batch=batch) as progress:

            def checkpoint(completed: int, total: int) -> None:
                progress.total = total
                progress.update(completed - progress.n)

            accepted = engine.diffusion.GenerationRequest.h3(
                engine.HostTensor.from_dlpack(video_noise),
                engine.HostTensor.from_dlpack(audio_noise),
                num_inference_steps=batch.num_inference_steps,
                video_shift=plan.flow_shift,
                audio_shift=plan.audio_flow_shift,
                schedule_policy="unique_consecutive",
                retain_trajectory=batch.return_trajectory_latents,
                **text_input,
            )
            output = self.owner.generate(accepted, checkpoint=checkpoint)
        video = torch.from_numpy(output.video)
        video = server_args.pipeline_config.post_decoding(video, server_args)
        trajectory = output.trajectory_latents
        times = output.trajectory_timesteps
        if output.audio is None:
            raise RuntimeError("MiniMax H3 engine result did not include audio")
        return OutputBatch(
            output=video,
            audio=torch.from_numpy(output.audio),
            audio_sample_rate=self.profile.rates[1],
            trajectory_latents=None
            if trajectory is None
            else torch.from_numpy(trajectory).swapaxes(0, 1),
            trajectory_timesteps=None if times is None else torch.from_numpy(times),
            metrics=batch.metrics,
        )


class FuriosaMiniMaxH3Pipeline(MiniMaxH3Pipeline):
    """Native SGLang request stages with compute and device lifetime in opt-engine."""

    pipeline_name = "MiniMaxH3Pipeline"
    pipeline_config_cls = FuriosaMiniMaxH3PipelineConfig
    _required_config_modules = ["tokenizer", "processor"]
    _model_index: dict[str, Any] | None = None
    _engine_pipeline: engine.diffusion.Pipeline | None = None

    def __init__(self, model_path: str, server_args: ServerArgs) -> None:
        import furiosa_opt_engine as engine

        self._model_index = None
        self._engine_pipeline = None
        normalize_and_validate_options(server_args)
        self._placement = engine.Placement.visible(
            range(engine.diffusion.Model.H3.profile.chips), range(8)
        )
        super().__init__(model_path, server_args)

    @override
    def _load_config(self) -> dict[str, Any]:
        if self._model_index is None:
            from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
                maybe_download_model,
                verify_model_config_and_directory,
            )

            # model_path is the sole selector; a repository root resolves to the fixed profile.
            subfolder = (
                None
                if (Path(self.model_path) / "model_index.json").is_file()
                else self.default_model_subfolder
            )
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
        configure_vaes(self, server_args)
        if (
            server_args.pipeline_config.output_audio_sample_rate != 32_000
            or server_args.pipeline_config.output_audio_channels != 2
            or server_args.pipeline_config.audio_vae_config.arch_config.sample_rate != 32_000
        ):
            raise ValueError("Furiosa MiniMax H3 requires stereo audio at 32 kHz")
        profile = engine.diffusion.Pipeline
        owner = profile.load(engine.Checkpoint(self.model_path), engine.Device(self._placement))
        if not isinstance(owner.profile, engine.diffusion.H3Profile):
            raise TypeError(f"engine loaded {type(owner).__name__}, expected MiniMax H3 pipeline")
        self._engine_pipeline = owner

        modules = dict(loaded_modules or {})
        modules["pipeline"] = owner
        return super().load_modules(server_args, modules)

    @override
    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        self.add_stage(InputValidationStage())
        self.add_stage(release_metadata.MiniMaxH3PartitionAdmissionStage(self.release_metadata))
        assert self._engine_pipeline is not None
        self.add_stage(_GenerationStage(self._engine_pipeline, self.modules["tokenizer"]))

    @override
    def add_stage(
        self, stage: PipelineStage, stage_name: str | None = None
    ) -> FuriosaMiniMaxH3Pipeline:
        super().add_stage(stage, stage_name)
        if isinstance(stage, InputValidationStage):
            super().add_stage(_T2VAProfileStage())
        return self


def seeded_noise(
    shapes: tuple[tuple[int, ...], tuple[int, ...]], seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep SGLang's independent, identically seeded CPU streams for the two modalities."""
    video = torch.randn(
        shapes[0], generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32
    )
    audio = torch.randn(
        shapes[1], generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32
    )
    return video, audio
