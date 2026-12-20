"""Execute native SGLang Wan requests with one engine-owned pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from diffusers.utils.torch_utils import randn_tensor
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import ComposedPipelineBase
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import InputValidationStage, PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from torch import nn
from typing_extensions import override

from furiosa_opt_engine.diffusion.wan import WanSampling, wan_sampling

from .config import FuriosaWanPipelineConfig, validate_options

if TYPE_CHECKING:
    from transformers import T5Tokenizer

    import furiosa_opt_engine as engine


class _InputStage(InputValidationStage):
    """Admit the compiled shape before SGLang processes seeds or media."""

    def __init__(self, defaults: WanSampling) -> None:
        super().__init__()
        self.defaults = defaults

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        _, steps, _, _ = validate_request(batch, self.defaults)
        if batch.num_inference_steps is None:
            batch.num_inference_steps = steps
        return super().forward(batch, server_args)


class _GenerateStage(PipelineStage):
    """Adapt the validated SGLang prompt and generator to a complete engine request."""

    def __init__(self, owner: engine.diffusion.wan.Pipeline, tokenizer: T5Tokenizer) -> None:
        super().__init__()
        self.owner = owner
        self.tokenizer = tokenizer
        self.sampling = wan_sampling(owner.boundary_ratio)

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        frames, steps, prompt, negative = validate_request(batch, self.sampling)
        generator = batch.generator
        if isinstance(generator, list) and len(generator) == 1:
            generator = generator[0]
        if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
            raise ValueError("Furiosa Wan requires one SGLang CPU generator")
        noise = randn_tensor(
            (1, *self.owner.noise_shape(frames)),
            generator=generator,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        with self.progress_bar(total=steps, batch=batch) as progress:

            def checkpoint(completed: int, total: int) -> None:
                progress.total = total
                progress.update(completed - progress.n)

            rgb = self.owner.generate(
                self._encode(prompt),
                self._encode(negative),
                noise[0].numpy(),
                num_frames=frames,
                num_inference_steps=steps,
                checkpoint=checkpoint,
            ).video
        # SGLang's output path consumes BCTHW tensors in [0, 1].
        video = torch.from_numpy(rgb).movedim(-1, 0).unsqueeze(0).add(1).div(2)
        video = server_args.pipeline_config.post_decoding(video, server_args)
        return OutputBatch(output=video, metrics=batch.metrics, usage=batch.usage)

    def _encode(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(
            prompt, add_special_tokens=True, truncation=True, max_length=512
        )


class FuriosaWanPipeline(ComposedPipelineBase):
    """Native SGLang admission and media output with Wan compute owned by opt-engine."""

    pipeline_name = "WanPipeline"
    pipeline_config_cls = FuriosaWanPipelineConfig
    is_video_pipeline = True
    _required_config_modules: list[str] = []

    def __init__(self, model_path: str, server_args: ServerArgs) -> None:
        validate_options(server_args)
        super().__init__(model_path, server_args)

    @override
    def load_modules(
        self, server_args: ServerArgs, loaded_modules: dict[str, nn.Module] | None = None
    ) -> dict[str, Any]:
        from transformers import T5Tokenizer

        import furiosa_opt_engine as engine

        if loaded_modules:
            raise ValueError("Furiosa Wan loads one complete engine pipeline")
        self._load_config()
        checkpoint = engine.Checkpoint(self.model_path)
        profile = engine.diffusion.wan.Pipeline
        profile.check(checkpoint)
        # Read the validated expert boundary before opening a device.
        boundary = json.loads((Path(self.model_path) / "model_index.json").read_bytes()).get(
            "boundary_ratio"
        )
        defaults = wan_sampling(boundary)
        if server_args.boundary_ratio not in (None, boundary):
            raise NotImplementedError(f"Furiosa Wan requires boundary_ratio={boundary}")
        if boundary is not None and not server_args.model_loaded.get("transformer_2", True):
            raise NotImplementedError("Furiosa Wan 2.2 requires transformer_2")
        shift = server_args.pipeline_config.flow_shift
        if shift not in (None, defaults.flow_shift):
            raise NotImplementedError(f"Furiosa Wan requires flow_shift={defaults.flow_shift}")
        tokenizer = T5Tokenizer.from_pretrained(
            str(Path(self.model_path) / "tokenizer"),
            local_files_only=True,
            truncation_side="right",
        )
        device = engine.Device(engine.Placement.visible(range(profile.chips), range(8)))
        owner = profile.load(checkpoint, device)
        return {"pipeline": owner, "tokenizer": tokenizer}

    @override
    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        del server_args
        self.add_stage(_InputStage(wan_sampling(self.modules["pipeline"].boundary_ratio)))
        self.add_stage(_GenerateStage(self.modules["pipeline"], self.modules["tokenizer"]))


def validate_request(batch: Req, defaults: WanSampling) -> tuple[int, int, str, str]:
    """Reject unsupported request controls before tokenizing or drawing noise."""
    import furiosa_opt_engine as engine

    params = batch.sampling_params
    if type(params.num_outputs_per_prompt) is not int or params.num_outputs_per_prompt != 1:
        raise ValueError("Furiosa Wan requires one output per prompt")
    prompt = params.prompt
    if isinstance(prompt, list) and len(prompt) == 1:
        prompt = prompt[0]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Furiosa Wan requires one nonempty text prompt")
    negative = params.negative_prompt
    if negative is not None and not isinstance(negative, str):
        raise ValueError("Furiosa Wan requires a text negative prompt")
    task = params.task_type
    if task is not None and str(getattr(task, "name", task)).lower() != "t2v":
        raise NotImplementedError("Furiosa Wan serves task_type=t2v only")
    if params.image_path or params.video_path or params.condition_inputs:
        raise NotImplementedError("Furiosa Wan serves text-to-video without conditioning media")
    if (
        isinstance(batch.prompt_embeds, torch.Tensor)
        or bool(batch.prompt_embeds)
        or batch.negative_prompt_embeds is not None
        or batch.latents is not None
    ):
        raise NotImplementedError("Furiosa Wan accepts text and a noise seed")
    frames = params.num_frames
    if type(frames) is not int or frames not in engine.diffusion.wan.Pipeline.frames:
        raise ValueError("Furiosa Wan requires 9 or 81 frames")
    if (params.width, params.height) != engine.diffusion.wan.Pipeline.output_size:
        raise ValueError("Furiosa Wan requires 832x480")
    steps = defaults.steps if params.num_inference_steps is None else params.num_inference_steps
    if type(steps) is not int or not 1 <= steps <= engine.diffusion.wan.Pipeline.max_steps:
        raise ValueError("Furiosa Wan num_inference_steps must be between 1 and 128")
    if params.guidance_scale != defaults.guidance or params.guidance_rescale != 0.0:
        raise NotImplementedError(f"Furiosa Wan requires guidance_scale={defaults.guidance}")
    if params.guidance_scale_2 not in (None, defaults.guidance_2):
        raise NotImplementedError(f"Furiosa Wan requires guidance_scale_2={defaults.guidance_2}")
    if batch.max_sequence_length not in (None, 512):
        raise NotImplementedError("Furiosa Wan requires max_sequence_length=512")
    if params.flow_shift not in (None, defaults.flow_shift):
        raise NotImplementedError(f"Furiosa Wan requires flow_shift={defaults.flow_shift}")
    if (
        params.enable_teacache
        or params.enable_cache_dit
        or params.enable_spectrum
        or params.quality == "high"
        or params.true_cfg_scale is not None
        or params.diffusers_kwargs
        or params.return_trajectory_latents
        or params.return_trajectory_decoded
    ):
        raise NotImplementedError("Furiosa Wan uses its compiled UniPC schedule without overrides")
    return frames, steps, prompt, negative or ""
