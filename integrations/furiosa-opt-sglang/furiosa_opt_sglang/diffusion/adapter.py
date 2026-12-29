"""Expose native H3 component calls through SGLang's Torch module interfaces."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from typing_extensions import override

import furiosa_opt_models as engine

from .inputs import Step


def upload(values: torch.Tensor, device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    return engine.Tensor.from_dlpack(values).to_device(device)


def download(values: engine.Tensor[engine.device.Dram], device: engine.Device) -> torch.Tensor:
    return torch.from_dlpack(values.to_host(device))


class TextEncoder(nn.Module):
    def __init__(
        self, component: engine.diffusion.Text[engine.device.Dram], device: engine.Device
    ) -> None:
        super().__init__()
        self.component = component
        self.accelerator = device

    def encode_ids(self, input_ids: torch.Tensor, **media: object) -> torch.Tensor:
        if media:
            raise NotImplementedError("Furiosa H3 text-to-video does not accept media inputs")
        tokens = upload(input_ids.to(torch.int32).flatten(), self.accelerator)
        return download(self.component.forward(self.accelerator, tokens), self.accelerator)


class Vae(nn.Module):
    """A decoder of video or audio latents."""

    def __init__(
        self, component: engine.diffusion.Vae[engine.device.Dram], device: engine.Device
    ) -> None:
        super().__init__()
        self.component = component
        self.accelerator = device

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        output = self.component.forward(self.accelerator, upload(latents, self.accelerator))
        return download(output, self.accelerator)


class VideoDecoder(Vae):
    def __init__(
        self,
        component: engine.diffusion.Vae[engine.device.Dram],
        device: engine.Device,
        *,
        processor: object,
    ) -> None:
        super().__init__(component, device)
        self.processor = processor

    def prepare_decoder_autocast_weights(self, dtype: torch.dtype) -> int:
        """The engine owns the decoder's weights, so none is cast for autocast."""
        del dtype
        return 0

    def decode_base(self, latents: torch.Tensor, *, on_frames: object = None) -> torch.Tensor:
        if on_frames is not None:
            raise NotImplementedError("Furiosa H3 video decoding does not stream frames")
        return self.decode(latents)


class AudioDecoder(Vae):
    def __init__(
        self,
        component: engine.diffusion.Vae[engine.device.Dram],
        device: engine.Device,
        *,
        sample_rate: int,
    ) -> None:
        super().__init__(component, device)
        self.sample_rate = sample_rate


class Transformer(nn.Module):
    # SGLang builds attention metadata for this backend; the engine runs the attention.
    _resolved_attention_backend: None = None

    def __init__(
        self, component: engine.diffusion.Denoiser[engine.device.Dram], device: engine.Device
    ) -> None:
        super().__init__()
        self.component = component
        self.accelerator = device
        # The latest request's prompt, and its metadata on the device, which its steps share.
        self.prompt: tuple[torch.Tensor, torch.Tensor] | None = None
        self.metadata: engine.diffusion.Metadata[engine.device.Dram] | None = None

    @override
    def forward(
        self,
        *,
        update_mask: torch.Tensor,
        block_combined_indices: torch.Tensor,
        local_embedding_layout: object,
        **call: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The engine computes its own layout and AdaLN, and `Step` refuses calls that mask rows.
        del update_mask, block_combined_indices, local_embedding_layout
        step = Step.parse(**call)
        latent = engine.diffusion.Latent.audio_video(
            upload(step.video, self.accelerator), upload(step.audio, self.accelerator)
        )
        output = self.component.forward(
            self.accelerator,
            engine.diffusion.Step(time=upload(step.time, self.accelerator), latent=latent),
            self.conditioning(step),
        )
        if output.audio is None:
            raise ValueError("H3 denoiser returned no audio velocity tensor")
        video = download(output.video, self.accelerator)
        return video[step.selected], download(output.audio, self.accelerator)

    def conditioning(self, step: Step) -> engine.diffusion.Metadata[engine.device.Dram]:
        """The metadata of the request of `step`, placed on the device at its first step."""
        prompt = step.condition, step.position
        if (
            self.metadata is None
            or self.prompt is None
            or not all(map(torch.equal, self.prompt, prompt))
        ):
            # The pipeline reserves device memory for one request's metadata.
            self.prompt = self.metadata = None
            operands = engine.diffusion.Input(
                condition=upload(step.condition, self.accelerator),
                position=engine.Tensor.from_dlpack(step.position),
            )
            self.metadata = self.component.metadata(operands).to_device(self.accelerator)
            # SGLang owns the condition's storage and may write the next request there.
            self.prompt = step.condition.clone(), step.position
        return self.metadata

    def prepare_adaln_plans(self, step_timesteps: list[torch.Tensor]) -> None:
        """The engine computes AdaLN; this adapter supplies no SGLang cache slots."""

    def _resolve_attention_backend_once(self) -> None:
        """SGLang resolves the backend before it reads `_resolved_attention_backend`."""
