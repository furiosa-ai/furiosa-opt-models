"""FLUX.1-dev's components computed through one engine pipeline, in vLLM-Omni's `FluxPipeline`.

The framework tokenizes, schedules, packs latents and post-processes the image. Each adapter
takes the arguments the framework's pipeline passes its component and returns what that
component returns, one batch row per engine call: the engine computes one 1024 by 1024 image.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, final
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from typing_extensions import override
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from .components import construct as construct_modules

if TYPE_CHECKING:
    import furiosa_opt_engine as engine

#: The `model_index.json` names of the components the engine serves.
COMPONENTS: Final = ("text_encoder", "text_encoder_2", "transformer", "vae")

#: The packed latent rows and their features of a 1024 by 1024 image.
IMAGE_ROWS: Final = 4096
#: The image's side, in pixels.
IMAGE_SIDE: Final = 1024
LATENT: Final = 64
#: The most steps whose modulations the engine computes ahead in one schedule.
SCHEDULED_STEPS: Final = 128


class _Component(nn.Module):
    """A tensor-free module that computes through the engine pipeline in place of `skeleton`."""

    def __init__(self, pipeline: engine.flux.Pipeline, skeleton: nn.Module) -> None:
        super().__init__()
        self.pipeline = pipeline
        # Outside the module registry, so traversals and device moves skip the replaced module.
        object.__setattr__(self, "skeleton", skeleton)

    @property
    def dtype(self) -> torch.dtype:
        """The precision the engine computes in, which the framework casts its outputs to."""
        return torch.bfloat16

    # The skeleton keeps host state the framework reads, such as a config.
    @override
    def __getattr__(self, name: str) -> nn.Module | torch.Tensor:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "skeleton"), name)


def _floats(values: torch.Tensor) -> list[torch.Tensor]:
    """The batch rows of `values` as contiguous host float32 tensors."""
    return [row.contiguous() for row in values.detach().to("cpu", torch.float32)]


def _ids(values: torch.Tensor) -> list[np.ndarray]:
    return [np.ascontiguousarray(row.numpy(), dtype=np.int32) for row in values.detach().cpu()]


@final
class ClipEncoder(_Component):
    """CLIP-L's pooled prompt embedding, as `CLIPTextModel(input_ids).pooler_output`."""

    @override
    def forward(self, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
        pooled = [torch.from_numpy(self.pipeline.pooled(row)) for row in _ids(input_ids)]
        return SimpleNamespace(pooler_output=torch.stack(pooled))


@final
class T5Encoder(_Component):
    """T5-XXL's prompt rows, as `T5EncoderModel(input_ids)[0]`."""

    @override
    def forward(self, input_ids: torch.Tensor, **_: object) -> tuple[torch.Tensor]:
        rows = [torch.from_numpy(self.pipeline.prompt(row)) for row in _ids(input_ids)]
        return (torch.stack(rows),)


@final
@dataclass(frozen=True)
class Scheduled:
    """The engine schedules of one generation's batch rows, and the conditioning they hold: its
    prompt rows, pooled embeddings and guidance scales, at the versions they were scheduled at."""

    ids: list[int]
    prompt: torch.Tensor
    pooled: torch.Tensor
    stamps: tuple[object, object]
    scales: list[float]

    def holds(self, prompt: torch.Tensor, pooled: torch.Tensor, scales: list[float]) -> bool:
        """Whether a step of `prompt`, `pooled` and `scales` is of this generation."""
        return (
            prompt is self.prompt
            and pooled is self.pooled
            and (_stamp(prompt), _stamp(pooled)) == self.stamps
            and scales == self.scales
        )


def _stamp(tensor: torch.Tensor) -> object:
    """`tensor`'s storage and, outside inference mode, its in-place version: inference tensors
    track none, and the framework's loop writes none of its conditioning."""
    return (tensor.data_ptr(), None if tensor.is_inference() else tensor._version)


@final
class Transformer(_Component):
    """FLUX.1-dev's velocity of the packed latents, as `FluxTransformer2DModel(..)[0]`."""

    in_channels: int = LATENT
    out_channels: int = LATENT
    guidance_embeds: bool = True
    #: The generation in progress, whose steps upload only their latents.
    scheduled: Scheduled | None = None

    @override
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.Tensor,
        guidance: torch.Tensor | None = None,
        img_ids: torch.Tensor | None = None,
        **_: object,
    ) -> tuple[torch.Tensor]:
        batch = hidden_states.shape[0]
        if tuple(hidden_states.shape[1:]) != (IMAGE_ROWS, LATENT):
            raise NotImplementedError(
                f"the engine computes 1024x1024 images: hidden_states {tuple(hidden_states.shape)}"
            )
        if img_ids is not None and img_ids.shape[-2] != IMAGE_ROWS:
            raise NotImplementedError(f"img_ids {tuple(img_ids.shape)} is not a 64x64 latent grid")
        if guidance is None:
            raise ValueError("FLUX.1-dev embeds guidance; the pipeline passes none")
        timesteps = [float(step) for step in timestep.detach().float().cpu().expand(batch)]
        scales = [float(scale) for scale in guidance.detach().float().cpu().expand(batch)]
        latents = _floats(hidden_states)
        velocity: list[np.ndarray | None] = [None] * batch
        scheduled = self.scheduled
        if scheduled is not None and scheduled.holds(
            encoder_hidden_states, pooled_projections, scales
        ):
            # The schedule holds the prompt rows embedded: the step uploads only its latents.
            velocity = [
                self.pipeline.scheduled_velocity(id, rows, step)
                for id, rows, step in zip(scheduled.ids, latents, timesteps, strict=True)
            ]
        if any(row is None for row in velocity):
            prompts = _floats(encoder_hidden_states)
            pooled = _floats(pooled_projections)
            velocity = [
                row
                if row is not None
                else self.pipeline.velocity(
                    rows, prompts[at], pooled[at], timesteps[at], scales[at]
                )
                for at, (row, rows) in enumerate(zip(velocity, latents, strict=True))
            ]
        return (torch.stack([torch.from_numpy(row) for row in velocity]).to(hidden_states.dtype),)


@final
class Vae(_Component):
    """The VAE decoder's image, as `AutoencoderKL.decode(z, return_dict=False)[0]`."""

    def decode(self, z: torch.Tensor, return_dict: bool = True) -> object:
        image = torch.stack(
            [torch.from_numpy(self.pipeline.decode(latents)) for latents in _floats(z)]
        )
        return (image,) if not return_dict else SimpleNamespace(sample=image)

    @property
    @override
    def dtype(self) -> torch.dtype:
        return torch.float32


ADAPTERS: Final[Mapping[str, type[_Component]]] = {
    "text_encoder": ClipEncoder,
    "text_encoder_2": T5Encoder,
    "transformer": Transformer,
    "vae": Vae,
}


class _Placeholder(nn.Module):
    """A component's place in the pipeline, holding only what it was built with."""

    def __init__(self, config: object = None, /, **kwargs: object) -> None:
        super().__init__()
        self.config = config if config is not None else SimpleNamespace(**kwargs)


def _hollow(module: nn.Module) -> nn.Module:
    """`module` without its parameters and buffers: the framework moves it next, and meta tensors
    cannot move."""
    for child in module.modules():
        for name, _ in [*child.named_parameters(recurse=False)]:
            child.register_parameter(name, None)
        for name, _ in [*child.named_buffers(recurse=False)]:
            child.register_buffer(name, None)
    return module


def construct(od_config: OmniDiffusionConfig, directory: Path) -> nn.Module:
    """The framework's `FluxPipeline` of `directory` on meta tensors, without its weights.

    The pipeline builds CLIP and the VAE with `from_pretrained`, which refuses the meta device;
    each is built from its config instead, as the engine computes it.
    """
    from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
    from transformers import CLIPTextConfig, CLIPTextModel

    def clip(path: str, *, subfolder: str, **_: object) -> nn.Module:
        return _hollow(CLIPTextModel(CLIPTextConfig.from_pretrained(path, subfolder=subfolder)))

    def vae(path: str, *, subfolder: str, **_: object) -> nn.Module:
        config = AutoencoderKL.load_config(path, subfolder=subfolder)
        return _hollow(AutoencoderKL.from_config(config))

    from vllm_omni.diffusion.models.flux import pipeline_flux

    with ExitStack() as stack:
        _ = stack.enter_context(patch.object(CLIPTextModel, "from_pretrained", clip))
        _ = stack.enter_context(patch.object(AutoencoderKL, "from_pretrained", vae))
        # The framework's T5 and transformer are tensor-parallel layers; the engine computes both.
        for name in ("T5EncoderModel", "FluxTransformer2DModel"):
            _ = stack.enter_context(patch.object(pipeline_flux, name, _Placeholder))
        return construct_modules(od_config, directory, COMPONENTS)


def compose(pipeline: nn.Module, engine_pipeline: engine.flux.Pipeline) -> nn.Module:
    """`pipeline` with each component the engine serves in place of its module."""
    sources: list[DiffusersPipelineLoader.ComponentSource] = getattr(
        pipeline, "weights_sources", []
    )
    if unserved := {source.prefix.split(".")[0] for source in sources} - set(COMPONENTS):
        raise ValueError(
            f"{type(pipeline).__name__} reads {sorted(unserved)}, which no engine component serves"
        )
    for name, adapter in ADAPTERS.items():
        skeleton = getattr(pipeline, name)
        setattr(pipeline, name, adapter(engine_pipeline, skeleton))
    # The loader reads this list after construction; the engine already holds these weights.
    sources.clear()
    forward = pipeline.forward

    def served(batch: DiffusionRequestBatch) -> object:
        for request in batch.requests:
            params = request.sampling_params
            # The framework warms up at 512x512; the engine warms up at the size it computes.
            if request.request_id.startswith(DUMMY_DIFFUSION_REQUEST_ID):
                params.height = params.width = IMAGE_SIDE
            elif (params.height or IMAGE_SIDE, params.width or IMAGE_SIDE) != (
                IMAGE_SIDE,
                IMAGE_SIDE,
            ):
                raise NotImplementedError(
                    f"the engine computes {IMAGE_SIDE}x{IMAGE_SIDE} images, "
                    f"not {params.width}x{params.height}"
                )
        return forward(batch)

    pipeline.forward = served
    diffuse = pipeline.diffuse

    transformer = pipeline.transformer

    def scheduled(*args: object, **kwargs: object) -> torch.Tensor:
        bound = inspect.signature(diffuse).bind(*args, **kwargs)
        transformer.scheduled = _schedule(engine_pipeline, bound.arguments)
        try:
            return diffuse(*args, **kwargs)
        finally:
            transformer.scheduled = None

    pipeline.diffuse = scheduled
    return pipeline


def _schedule(
    engine_pipeline: engine.flux.Pipeline, arguments: dict[str, object]
) -> Scheduled | None:
    """Every step's modulations of each batch row computed ahead, with the timesteps exactly as
    the loop will pass them to the transformer: `t` in the latents' dtype, over 1000; and each
    row's prompt rows embedded once."""
    latents = arguments["latents"]
    timesteps = arguments["timesteps"]
    prompt = arguments["prompt_embeds"]
    pooled = arguments["pooled_prompt_embeds"]
    guidance = arguments["guidance"]
    if (
        not (
            isinstance(latents, torch.Tensor)
            and isinstance(timesteps, torch.Tensor)
            and isinstance(prompt, torch.Tensor)
            and isinstance(pooled, torch.Tensor)
            and isinstance(guidance, torch.Tensor)
        )
        or len(timesteps) > SCHEDULED_STEPS
    ):
        return None
    steps = [float(t.to(dtype=latents.dtype) / 1000) for t in timesteps]
    scales = [float(scale) for scale in guidance.detach().float().cpu().expand(pooled.shape[0])]
    ids = [
        engine_pipeline.schedule(steps, rows, row, scale)
        for rows, row, scale in zip(_floats(prompt), _floats(pooled), scales, strict=True)
    ]
    return Scheduled(ids, prompt, pooled, (_stamp(prompt), _stamp(pooled)), scales)
