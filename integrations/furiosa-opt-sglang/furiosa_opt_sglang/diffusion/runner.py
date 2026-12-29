"""SGLang's H3 pipeline over engine-owned components.

- `FuriosaMiniMaxH3Pipeline` loads the engine's components and keeps SGLang's request stages.
- `TextEncoder`, `Transformer`, `VideoDecoder` and `AudioDecoder` expose each component's calls
  through the Torch module interfaces those stages call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import MiniMaxH3Pipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages import InputValidationStage, PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    release_metadata,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from torch import nn
from typing_extensions import override

import furiosa_opt_models as engine

from .config import (
    FuriosaMiniMaxH3PipelineConfig,
    admit,
    configure_vaes,
    normalize_and_validate_options,
)
from .inputs import CHIPS, SAMPLE_RATE, Step

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req


class Admission(PipelineStage):
    @override
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        admit(batch)
        return batch


class FuriosaMiniMaxH3Pipeline(MiniMaxH3Pipeline):
    """Native SGLang request stages with compute and device lifetime in the engine."""

    pipeline_config_cls = FuriosaMiniMaxH3PipelineConfig

    def __init__(self, model_path: str, server_args: ServerArgs) -> None:
        normalize_and_validate_options(server_args)
        self._placement = engine.Placement.visible(range(CHIPS), range(engine.Placement.PE_COUNT))
        super().__init__(model_path, server_args)

    @override
    def _load_config(self) -> dict[str, Any]:
        from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
            maybe_download_model,
            verify_model_config_and_directory,
        )

        # A modular repository also has an index; only the release marker selects a profile.
        index = Path(self.model_path) / "model_index.json"
        release = json.loads(index.read_text()).get("_minimax_h3") if index.is_file() else None
        subfolder = None if isinstance(release, dict) else self.default_model_subfolder
        # H3's video VAE weights live under source_path. The engine validates that weight tree;
        # SGLang's flat component-weight glob is not this profile's layout.
        root = maybe_download_model(
            self.model_path,
            allow_patterns=[f"{subfolder}/**"] if subfolder else None,
            revision=self.server_args.revision,
            force_diffusers_model=False,
        )
        self.model_path = str(Path(root) / subfolder) if subfolder else root
        config = verify_model_config_and_directory(self.model_path)
        self.release_metadata = release_metadata.MiniMaxH3ReleaseMetadata.from_model_index(config)
        return config

    @override
    def load_modules(
        self, server_args: ServerArgs, loaded_modules: dict[str, nn.Module] | None = None
    ) -> dict[str, Any]:
        _ = self._load_config()
        if (partition := self.release_metadata.partition) != "fl2va":
            raise ValueError(
                "Furiosa MiniMax H3 loads only the FL2VA partition; "
                f"checkpoint declares {partition!r}"
            )
        processor = configure_vaes(self, server_args)
        config = server_args.pipeline_config
        if (
            config.output_audio_sample_rate != SAMPLE_RATE
            or config.output_audio_channels != 2
            or config.audio_vae_config.arch_config.sample_rate != SAMPLE_RATE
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
            "audio_vae": AudioDecoder(audio, device, sample_rate=SAMPLE_RATE),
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
