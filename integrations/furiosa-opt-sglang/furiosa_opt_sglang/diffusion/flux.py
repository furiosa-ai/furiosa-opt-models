"""FLUX.1-dev's components computed through one engine pipeline, in SGLang Diffusion's
`FluxPipeline`.

The framework tokenizes, prepares and packs the latents, schedules the steps and post-processes
the image; the engine computes CLIP-L's pooled embedding, T5-XXL's prompt rows, the transformer's
velocity and the VAE decoder's image on one RNGD chip, one batch row per call. The engine computes
one 1024 by 1024 image.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, final

import numpy as np
import torch
from sglang.multimodal_gen.configs.pipeline_configs.flux import FluxPipelineConfig
from sglang.multimodal_gen.configs.sample.flux import FluxSamplingParams
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.pipelines.flux import FluxPipeline, prepare_mu
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from torch import nn
from typing_extensions import override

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
    """A tensor-free module that computes through the engine pipeline, with the component's
    config the framework reads."""

    def __init__(self, pipeline: engine.flux.Pipeline, config: dict[str, object]) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.config = SimpleNamespace(**config)

    @property
    def dtype(self) -> torch.dtype:
        """The precision the engine computes in."""
        return torch.bfloat16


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
        return SimpleNamespace(
            pooler_output=torch.stack(pooled), last_hidden_state=None, hidden_states=None
        )


@final
class T5Encoder(_Component):
    """T5-XXL's prompt rows, as `T5EncoderModel(input_ids).last_hidden_state`."""

    @override
    def forward(self, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
        rows = [torch.from_numpy(self.pipeline.prompt(row)) for row in _ids(input_ids)]
        return SimpleNamespace(
            last_hidden_state=torch.stack(rows), pooler_output=None, hidden_states=None
        )


@final
class Transformer(_Component):
    """FLUX.1-dev's transformer, which `DenoisingStage` steps through the engine's schedules."""


@final
class Vae(_Component):
    """The VAE decoder's image, as `AutoencoderKL.decode(z, return_dict=False)[0]`."""

    def decode(self, z: torch.Tensor, **_: object) -> torch.Tensor:
        return torch.stack(
            [torch.from_numpy(self.pipeline.decode(latents)) for latents in _floats(z)]
        )

    @property
    @override
    def dtype(self) -> torch.dtype:
        return torch.float32


ADAPTERS: Final = {
    "text_encoder": ClipEncoder,
    "text_encoder_2": T5Encoder,
    "transformer": Transformer,
    "vae": Vae,
}


@final
class DenoisingStage(PipelineStage):
    """Every step's velocity through one engine schedule of each batch row, which computes its
    modulations ahead and embeds its prompt rows once, then the framework's scheduler step.

    SGLang's FLUX transformer receives the scheduler's timestep over 1000 and the embedded
    guidance scale times 1000, so the engine receives the timestep over 1000 and the scale.
    """

    def __init__(self, transformer: Transformer, scheduler: object) -> None:
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler

    @property
    @override
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    @override
    def default_workload_iterations(self, batch: Req, num_inference_steps: int) -> int:
        return num_inference_steps

    @torch.no_grad()
    @override
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        if batch.do_classifier_free_guidance:
            raise NotImplementedError(
                "FLUX.1-dev embeds its guidance; the engine computes no negative prompt"
            )
        config = server_args.pipeline_config
        latents: torch.Tensor = batch.latents
        if tuple(latents.shape[1:]) != (IMAGE_ROWS, LATENT):
            raise NotImplementedError(
                f"the engine computes {IMAGE_SIDE}x{IMAGE_SIDE} images: "
                f"latents {tuple(latents.shape)}"
            )
        rows = latents.shape[0]
        prompt = config.get_pos_prompt_embeds(batch)
        pooled = batch.pooled_embeds[0]
        if prompt.shape[0] != rows or pooled.shape[0] != rows:
            raise ValueError(
                f"{rows} latent rows of {prompt.shape[0]} prompts and {pooled.shape[0]} pooled"
            )
        timesteps: torch.Tensor = batch.timesteps
        scheduler = batch.scheduler
        if len(timesteps) > SCHEDULED_STEPS:
            raise NotImplementedError(f"the engine schedules at most {SCHEDULED_STEPS} steps")
        scale = float(config.embedded_cfg_scale)
        steps = [float(t) / 1000 for t in timesteps.detach().to("cpu", torch.float32)]
        pipeline = self.transformer.pipeline
        self.log_info("scheduling %d rows of %d steps at guidance %s", rows, len(steps), scale)
        ids = [
            pipeline.schedule(steps, prompt_rows, row, scale)
            for prompt_rows, row in zip(_floats(prompt), _floats(pooled), strict=True)
        ]
        with self.progress_bar(total=len(steps), batch=batch) as progress:
            for t, step in zip(timesteps, steps, strict=True):
                velocity = []
                for id, row in zip(ids, _floats(latents), strict=True):
                    computed = pipeline.scheduled_velocity(id, row, step)
                    if computed is None:
                        raise RuntimeError(f"the engine no longer keeps schedule {id}")
                    velocity.append(torch.from_numpy(computed))
                noise = torch.stack(velocity).to(torch.bfloat16)
                latents = scheduler.step(
                    model_output=noise, timestep=t, sample=latents, return_dict=False
                )[0]
                progress.update()
        batch.latents = config.post_denoising_loop(latents, batch)
        return batch


@final
class Pipeline(FluxPipeline):
    """SGLang's `FluxPipeline`, with the components the engine computes in place of its modules
    and the engine's schedules in place of its denoising stage."""

    pipeline_name = "FluxPipeline"

    @override
    def load_modules(
        self, server_args: ServerArgs, loaded_modules: dict[str, nn.Module] | None = None
    ) -> dict[str, object]:
        served = served_modules(server_args, Path(_directory(self.model_path, server_args)))
        return super().load_modules(server_args, {**served, **(loaded_modules or {})})

    @override
    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        self.add_standard_t2i_stages(
            text_encoder_key=["text_encoder", "text_encoder_2"],
            tokenizer_key=["tokenizer", "tokenizer_2"],
            text_encoding_stage_name="prompt_encoding_stage_primary",
            prepare_extra_timestep_kwargs=[prepare_mu],
        )

    @override
    def add_standard_denoising_stage(self, *_: object, **__: object) -> Pipeline:
        _ = self.add_stage_factory(
            RoleType.DENOISER,
            lambda: DenoisingStage(self.get_module("transformer"), self.get_module("scheduler")),
            "denoising_stage",
        )
        return self


def _directory(model_path: str, server_args: ServerArgs) -> str:
    from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import maybe_download_model

    return maybe_download_model(
        model_path, force_diffusers_model=True, revision=server_args.revision
    )


def _config(directory: Path, name: str) -> dict[str, object]:
    document = json.loads((directory / name / "config.json").read_text())
    return {key: value for key, value in document.items() if not key.startswith("_")}


def served_modules(server_args: ServerArgs, directory: Path) -> dict[str, nn.Module]:
    """The engine-backed components of the checkpoint at `directory`, on one RNGD chip, with the
    framework's architecture configs updated as its loaders would."""
    refuse(server_args)
    configs = {name: _config(directory, name) for name in COMPONENTS}
    pipeline_config = server_args.pipeline_config
    pipeline_config.dit_config.update_model_arch(configs["transformer"])
    vae_config = pipeline_config.vae_config
    vae_config.update_model_arch(configs["vae"])
    if hasattr(vae_config, "post_init"):
        vae_config.post_init()
    pipeline = load(directory)
    return {name: adapter(pipeline, configs[name]) for name, adapter in ADAPTERS.items()}


def load(directory: Path) -> engine.flux.Pipeline:
    """FLUX.1-dev's engine pipeline on the first visible chip."""
    import furiosa_opt_engine as engine

    checkpoint = engine.Checkpoint(directory)
    options = engine.LoadOptions()
    options.parse(checkpoint)
    device = engine.Device(engine.Placement.visible([0], range(8)))
    pipeline = options.load(checkpoint, device)
    if not isinstance(pipeline, engine.flux.Pipeline):
        raise TypeError(f"{type(pipeline).__name__} is not the selected FLUX.1 pipeline")
    return pipeline


def refuse(server_args: ServerArgs) -> None:
    """Refuse framework choices the engine pipeline does not serve."""
    if server_args.num_gpus != 1:
        raise NotImplementedError("one SGLang worker drives the FLUX.1 pipeline's RNGD chip")
    if server_args.lora_path:
        raise NotImplementedError("FLUX.1 loads its checkpoint precision without LoRA adapters")
    if server_args.enable_torch_compile:
        raise NotImplementedError("the engine compiles its own FLUX.1 kernels")


def register() -> None:
    """Serve FLUX.1 through the engine wherever SGLang selects its `FluxPipeline`."""
    from sglang.multimodal_gen.registry import register_pipeline

    register_pipeline(
        Pipeline,
        sampling_param_cls=FluxSamplingParams,
        pipeline_config_cls=FluxPipelineConfig,
        overwrite=True,
    )
