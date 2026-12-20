"""Wan 2.1 and 2.2 text-to-video requests over one four-chip pipeline."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import torch
from diffusers.utils.torch_utils import randn_tensor
from torch import nn
from typing_extensions import override
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoValueRange,
)
from vllm_omni.diffusion.request import (
    DUMMY_DIFFUSION_REQUEST_ID,
    OmniDiffusionRequest,
    resolve_video_num_frames,
)
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError

if TYPE_CHECKING:
    from transformers import T5Tokenizer

    import furiosa_opt_engine as engine


@dataclass(frozen=True)
class Sampling:
    """The native UniPC and guidance settings accepted by Omni for one checkpoint."""

    steps: int
    flow_shift: int
    guidance: int
    guidance_2: int | None = None
    boundary_ratio: float | None = None


def sampling(boundary_ratio: float | None) -> Sampling:
    if boundary_ratio is None:
        return Sampling(steps=50, flow_shift=3, guidance=5)
    # At 480p A14B uses shift 12 even though its stored scheduler declares 3.
    # Omni's Wan denoising loop applies the first scale at and above the boundary.
    return Sampling(
        steps=40,
        flow_shift=12,
        guidance=4,
        guidance_2=3,
        boundary_ratio=boundary_ratio,
    )


def validate_config(config: OmniDiffusionConfig, boundary_ratio: float | None) -> None:
    # The scheduler lives outside the worker. Changing only the worker's copy cannot
    # narrow the request batches admitted by the stock Wan deploy configuration.
    if config.max_num_seqs != 1:
        raise NotImplementedError("Wan requires --max-num-seqs 1 for serial requests")
    parallel = config.parallel_config
    if parallel.use_hsdp:
        raise NotImplementedError("Wan loads one complete pipeline without HSDP")
    # Omni's worker count excludes the component-specific parallel degrees.
    if parallel.text_encoder_tp_size != 1:
        raise NotImplementedError("Wan requires text_encoder_tp_size=1")
    if parallel.vae_patch_parallel_size != 1 or parallel.vae_parallel_mode != "tile":
        raise NotImplementedError("Wan requires vae_patch_parallel_size=1, vae_parallel_mode=tile")
    if config.step_execution or config.streaming_output:
        raise NotImplementedError("Wan serves complete requests without step execution")
    if config.task_type not in (None, "t2v"):
        raise NotImplementedError("Wan serves text-to-video only")
    if config.boundary_ratio not in (None, boundary_ratio):
        if boundary_ratio is None:
            raise NotImplementedError("Wan 2.1 serves single-transformer text-to-video only")
        raise NotImplementedError(f"Wan 2.2 requires boundary_ratio={boundary_ratio}")
    if any(
        not config.model_loaded.get(name, True) for name in ("text_encoder", "transformer", "vae")
    ):
        raise NotImplementedError("Wan requires its text encoder, transformer and VAE")
    if boundary_ratio is not None and not config.model_loaded.get("transformer_2", True):
        raise NotImplementedError("Wan 2.2 requires transformer_2")
    shift = sampling(boundary_ratio).flow_shift
    if config.flow_shift not in (None, shift):
        raise NotImplementedError(f"Wan requires UniPC flow_shift={shift}")
    if config.enable_prompt_embed_cache:
        raise NotImplementedError("Wan does not cache prompt embeddings")
    attention = config.diffusion_attention_config
    if attention.default is not None or attention.per_role:
        raise NotImplementedError("Wan does not support diffusion attention overrides")
    if (
        config.diffusion_kv_cache_dtype not in (None, "auto", "float")
        or config.diffusion_kv_cache_skip_step_indices
        or config.diffusion_kv_cache_skip_layer_indices
    ):
        raise NotImplementedError("Wan does not support diffusion KV cache quantization")
    if config.diffusion_kv_mode is not DiffusionKVCacheMode.DENSE_LEGACY or any(
        config.omni_kv_config.get(key) for key in ("need_recv_cache", "need_send_cache")
    ):
        raise NotImplementedError("Wan does not support paged or transferred KV caches")
    if config.dtype != torch.bfloat16:
        raise NotImplementedError("Wan requires bfloat16 model execution")


@final
class WanPipeline(nn.Module):
    """Omni owns tokenization, the request generator and video presentation.

    The engine owns UMT5, both guidance branches, UniPC and the causal decoder.
    """

    device = torch.device("cpu")

    def __init__(self, owner: engine.wan.Pipeline, tokenizer: T5Tokenizer) -> None:
        super().__init__()
        self.owner = owner
        self.tokenizer = tokenizer
        self.sampling = sampling(owner.boundary_ratio)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """The Omni loader calls this after the engine has loaded all components."""
        for name, _ in weights:
            raise ValueError(f"Wan received an unexpected framework weight {name}")
        return set()

    @override
    def forward(self, batch: DiffusionRequestBatch) -> list[DiffusionOutput]:
        if batch.num_reqs != 1:
            error = OmniClientError("Wan requires one request per batch")
            return [DiffusionOutput.from_exception(error) for _ in batch.requests]
        request = batch.requests[0]
        try:
            frames, steps = profile(request, self.sampling)
            prompt, negative = prompts(request)
            generator = request.sampling_params.generator
            if isinstance(generator, list) and len(generator) == 1:
                generator = generator[0]
            if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
                raise OmniClientError("Wan requires one CPU generator from the Omni worker")
        except OmniClientError as error:
            # An exception escaping the worker RPC loses its client-error status.
            return [DiffusionOutput.from_exception(error)]

        positive_ids = self._encode(prompt)
        negative_ids = self._encode(negative)
        noise = randn_tensor(
            (1, 16, (frames - 1) // 4 + 1, 60, 104),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        rgb = self.owner.generate(
            positive_ids,
            negative_ids,
            noise[0].numpy(),
            num_frames=frames,
            num_inference_steps=steps,
        )
        video = VideoMediaOutput(
            tensor=torch.from_numpy(rgb).movedim(-1, 0).unsqueeze(0),
            spec=VideoTensorSpec(
                layout=VideoTensorLayout.BCTHW,
                encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
            ),
        )
        return [DiffusionOutput(media=DiffusionMediaOutput(video=video))]

    def _encode(self, text: str) -> list[int]:
        # Match Omni's Wan whitespace normalization. UMT5 pads after receiving the live IDs.
        return self.tokenizer.encode(
            " ".join(text.split()), add_special_tokens=True, truncation=True, max_length=512
        )


def prompts(request: OmniDiffusionRequest) -> tuple[str, str]:
    prompt = request.prompt
    if isinstance(prompt, str):
        positive, negative = prompt, ""
    elif isinstance(prompt, dict):
        if prompt.get("multi_modal_data") or any(
            DiffusionRequestBatch.get_prompt_field(prompt, field) is not None
            for field in (
                "prompt_embeds",
                "negative_prompt_embeds",
                "prompt_token_ids",
                "prompt_ids",
                "negative_prompt_ids",
                "model_intermediate_buffer",
            )
        ):
            raise OmniClientError("Wan accepts text without media, token IDs or embeddings")
        positive, negative = prompt.get("prompt"), prompt.get("negative_prompt")
    else:
        raise OmniClientError("Wan requires a text prompt")
    if not isinstance(positive, str) or not positive.strip():
        raise OmniClientError("Wan requires a nonempty text prompt")
    if negative is not None and not isinstance(negative, str):
        raise OmniClientError("Wan requires a text negative_prompt")
    return positive, negative or ""


def profile(request: OmniDiffusionRequest, defaults: Sampling) -> tuple[int, int]:
    """Resolve the frame and step counts before drawing noise or calling the engine."""
    params = request.sampling_params
    steps = defaults.steps if params.num_inference_steps is None else params.num_inference_steps
    if type(steps) is not int or not 1 <= steps <= 128:
        raise OmniClientError("Wan num_inference_steps must be between 1 and 128")
    if type(params.num_outputs_per_prompt) is not int or params.num_outputs_per_prompt != 1:
        raise OmniClientError("Wan requires one output per prompt")
    # True and 1.0 also compare equal to Omni's integer frame sentinel.
    frames = params.num_frames
    if type(frames) is not int:
        raise OmniClientError("Wan num_frames must be an integer")
    # Only the engine's startup probe needs the shortest compiled video and a CFG exception.
    warmup = (
        request.request_id == DUMMY_DIFFUSION_REQUEST_ID
        and params.width == params.height == 512
        and frames == 1
        and steps == 2
        and params.guidance_scale == 0.0
    )
    if warmup:
        frames = 9
    else:
        frames = resolve_video_num_frames(frames, default_num_frames=81, is_dummy_run=False)
        if (
            params.width not in (None, 832)
            or params.height not in (None, 480)
            or frames not in (9, 81)
        ):
            raise OmniClientError("Wan requires 832x480 and 9 or 81 frames")
    if params.max_sequence_length not in (None, 512):
        raise OmniClientError("Wan requires max_sequence_length=512")
    # Omni fills an omitted second scale from the first, even for the zero-guidance probe.
    guidance = defaults.guidance
    if (
        (not warmup and params.guidance_scale_provided and params.guidance_scale != guidance)
        or params.guidance_rescale != 0.0
        or params.cfg_normalize
        or params.true_cfg_scale is not None
    ):
        raise OmniClientError(f"Wan requires guidance_scale={guidance}")
    if defaults.boundary_ratio is None:
        if params.guidance_scale_2_provided or params.boundary_ratio is not None:
            raise OmniClientError("Wan 2.1 has no second transformer or guidance scale")
    else:
        if params.guidance_scale_2_provided and params.guidance_scale_2 != defaults.guidance_2:
            raise OmniClientError(f"Wan 2.2 requires guidance_scale_2={defaults.guidance_2}")
        if params.boundary_ratio not in (None, defaults.boundary_ratio):
            raise OmniClientError(f"Wan 2.2 requires boundary_ratio={defaults.boundary_ratio}")
    solver: object = params.extra_args.get("sample_solver", "unipc")
    if (
        not isinstance(solver, str)
        or solver.strip().lower() != "unipc"
        or params.extra_args.get("flow_shift") not in (None, defaults.flow_shift)
        or params.timesteps is not None
        or params.timestep is not None
        or params.sigmas is not None
        or params.extra_step_kwargs
        or params.eta != 0.0
    ):
        raise OmniClientError(
            f"Wan requires UniPC with flow_shift={defaults.flow_shift} and its own timetable"
        )
    if (
        params.latents is not None
        or params.image_latent is not None
        or params.audio_latents is not None
        or params.output_type not in (None, "np", "pt", "pil")
        or params.return_trajectory_latents
        or params.return_trajectory_decoded
    ):
        raise OmniClientError("Wan accepts a noise seed and returns decoded video only")
    if params.lora_request is not None:
        raise OmniClientError("Wan does not support LoRA adapters")
    # Omni can carry references and sizing controls outside the multimodal prompt.
    for name in (
        "video_path",
        "audio_path",
        "aspect_ratio",
        "short_edge",
        "start_time_seconds",
        "sound_duration",
    ):
        if params.extra_args.get(name) is not None:
            raise OmniClientError(f"Wan text-to-video does not support {name}")
    if params.extra_args.get("generate_sound"):
        raise OmniClientError("Wan generates video without audio")
    if params.extra_args.get("preencode_mp4"):
        raise OmniClientError("Wan leaves MP4 encoding to the server")
    return frames, steps
