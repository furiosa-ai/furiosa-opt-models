# pyright: reportImportCycles=false
"""Compose a framework pipeline whose architecture modules compute through engine components."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Iterable, Mapping
from contextlib import AbstractContextManager, ExitStack
from copy import copy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias, cast, final
from unittest.mock import patch

import safetensors
import safetensors.torch
import torch
from safetensors.torch import load_file
from torch import nn
from torch.utils.dlpack import from_dlpack
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from typing_extensions import override
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.offloader.module_collector import ModuleDiscovery
from vllm_omni.diffusion.registry import initialize_model
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, bindings
from furiosa_opt_vllm.diffusion.config import Pipeline, verify
from furiosa_opt_vllm.diffusion.inputs import FRAMES, Step

if TYPE_CHECKING:
    Component: TypeAlias = (
        engine.diffusion.Text[engine.device.Dram]
        | engine.diffusion.Vae[engine.device.Dram]
        | engine.diffusion.Denoiser[engine.device.Dram]
    )

# The frames vLLM-Omni usually muxes at once, which bound each transfer to the video encoder.
CHUNK_FRAMES: Final = 17


@final
class Runner(DiffusionModelRunner):
    @override
    def load_model(
        self,
        memory_pool_context_fn: Callable[..., AbstractContextManager[object]] | None = None,
        load_format: str = "default",
        custom_pipeline_name: str | None = None,
        initialize_lora: Callable[[], None] | None = None,
    ) -> None:
        if load_format != "default" or custom_pipeline_name is not None:
            raise ValueError(
                "a pipeline loads through the engine, without a load format or custom pipeline"
            )
        super().load_model(
            memory_pool_context_fn,
            "custom_pipeline",
            f"{__name__}.build",
            initialize_lora=initialize_lora,
        )
        if self.od_config.cache_backend == "tea_cache":
            from furiosa_opt_vllm.diffusion.teacache import adopt

            assert isinstance(self.pipeline, nn.Module)
            adopt(self.pipeline)


def build(*, od_config: OmniDiffusionConfig) -> nn.Module:
    """The pipeline `od_config` names, computing through the engine's components."""
    if od_config.model_class_name == bindings.PIPELINE:
        verify(od_config)
    source = Pipeline.served(od_config)
    # Preserve the engine's architecture refusal before fetching weights.
    _ = engine.Diffusion(source.config())
    if od_config.model_class_name != bindings.PIPELINE:
        raise Refused("model_class_name", f"loads no {od_config.model_class_name}")
    model = engine.Diffusion(source.open())
    served = [name for name in ADAPTERS if od_config.model_loaded.get(name, True)]
    registered = construct(od_config, source.directory(), served)
    device = engine.Device(
        engine.Placement.visible(range(model.spec.chips), range(engine.Placement.PE_COUNT))
    )
    pipeline = model.to_device(device)
    od_config.max_num_seqs = pipeline.spec.max_num_seqs
    available: dict[str, Component] = {
        "transformer": pipeline.experts()["default"],
        "text_encoder": pipeline.text(),
        "video_vae": pipeline.video(),
    }
    if (audio := pipeline.audio()) is not None:
        available["audio_vae"] = audio
    return compose(registered, {name: available[name] for name in served}, device)


def construct(od_config: OmniDiffusionConfig, directory: Path, names: Iterable[str]) -> nn.Module:
    """Build the registry's pipeline of `directory` on meta tensors, the module of each component
    in `names`, by its `model_index.json` name, without its weights. Keep framework model
    resolution on this local directory without changing the caller's configuration."""
    # TODO(upstream): pipelines take no prebuilt components; a component argument to their
    # constructor would replace this build-then-swap, the checkpoint-code stand-in and the check.
    with ExitStack() as stack:
        for name in names:
            path = directory / name
            # A component that names checkpoint code is built by it.
            config = json.loads((path / "config.json").read_bytes())
            reference = config.get("auto_map", {}).get("AutoModel")
            if reference is None:
                continue
            if not od_config.trust_remote_code:
                raise ValueError(f"building {path} runs checkpoint code; pass trust_remote_code")
            remote = get_class_from_dynamic_module(reference, str(path))
            _ = stack.enter_context(
                patch.object(remote, "from_pretrained", partial(skeleton, remote.from_pretrained))
            )
        _ = stack.enter_context(torch.device("meta"))
        resolved = copy(od_config)
        resolved.model = str(directory)
        return initialize_model(resolved)


def compose(
    pipeline: nn.Module, components: Mapping[str, Component], npu: engine.Device
) -> nn.Module:
    """`pipeline` with each engine component on `npu`, by its `model_index.json` name, in place of
    its module."""
    discovered = ModuleDiscovery.discover(pipeline)
    modules = dict(
        zip(
            [*discovered.dit_names, *discovered.encoder_names, *discovered.vae_names],
            [*discovered.dits, *discovered.encoders, *discovered.vaes],
            strict=True,
        )
    )
    if missing := components.keys() - modules.keys():
        raise ValueError(f"{type(pipeline).__name__} has no module for {sorted(missing)}")
    # The loader reads this list after construction; the engine already holds these weights.
    sources: list[DiffusersPipelineLoader.ComponentSource] = getattr(
        pipeline, "weights_sources", []
    )
    if unserved := {source.prefix.split(".")[0] for source in sources} - components.keys():
        raise ValueError(
            f"{type(pipeline).__name__} reads {sorted(unserved)}, which no engine component serves"
        )

    def replace(old: nn.Module, new: nn.Module) -> None:
        for alias, child in [*pipeline.named_modules(remove_duplicate=False)]:
            if child is old:
                pipeline.set_submodule(alias, new)

    for name, component in components.items():
        # A framework wrapper keeps its tiling and reaches the checkpoint architecture as `model`.
        wrapper = modules[name]
        architecture = dict(wrapper.named_children()).get("model", wrapper)
        replace(architecture, ADAPTERS[name](component, architecture, npu))
        if (
            name == "video_vae"
            and wrapper is not architecture
            and hasattr(wrapper, "decode_with_chunks")
        ):
            # The upstream chunk loop calls private decoder primitives, bypassing decode_base.
            # Intercept that outer protocol while retaining the engine-backed inner model.
            replace(wrapper, ChunkedVideoVae(component, wrapper, npu))
    sources.clear()
    return pipeline


class Adapter(nn.Module):
    """A tensor-free module that computes through an engine component in place of `skeleton`."""

    def __init__(self, component: Component, skeleton: nn.Module, npu: engine.Device) -> None:
        super().__init__()
        self.component: Component = component
        # The device the component's weights lie on, which closes once nothing refers to it.
        self.npu: engine.Device = npu
        # Outside the module registry, so traversals and device moves skip the replaced module.
        self.__dict__["skeleton"] = skeleton

    def compute(self, operand: torch.Tensor) -> torch.Tensor:
        """The component's one output of `operand`, back on the host."""
        assert not isinstance(self.component, engine.diffusion.Denoiser)
        values = engine.Tensor.from_dlpack(operand).to_device(self.npu)
        return from_dlpack(self.component.forward(self.npu, values).to_host(self.npu))

    # The engine answers architecture calls; the skeleton keeps host state such as a processor.
    @override
    def __getattr__(self, name: str) -> nn.Module | torch.Tensor:
        try:
            return super().__getattr__(name)
        except AttributeError:
            owner = self.component if hasattr(self.component, name) else self.skeleton
            return getattr(owner, name)


class Transformer(Adapter):
    """Expose the denoiser call contract supported by its framework module."""

    def __init__(self, component: Component, skeleton: nn.Module, npu: engine.Device) -> None:
        super().__init__(component, skeleton, npu)
        self.prompt: tuple[torch.Tensor, torch.Tensor] | None = None
        self.metadata: engine.diffusion.Metadata[engine.device.Dram] | None = None

    @property
    def denoiser(self) -> engine.diffusion.Denoiser[engine.device.Dram]:
        assert isinstance(self.component, engine.diffusion.Denoiser)
        return self.component

    @override
    def forward(self, **call: object) -> tuple[torch.Tensor, torch.Tensor]:
        step = cast("Callable[..., Step]", Step.parse)(**call)
        output = self.denoiser.forward(self.npu, step.to_engine(self.npu), self.conditioning(step))
        return self.velocities(output, step)

    def conditioning(self, step: Step) -> engine.diffusion.Metadata[engine.device.Dram]:
        prompt = step.condition, step.position
        if (
            self.metadata is None
            or self.prompt is None
            or not all(map(torch.equal, self.prompt, prompt))
        ):
            self.prompt = self.metadata = None
            operands = engine.diffusion.Input(
                condition=engine.Tensor.from_dlpack(step.condition).to_device(self.npu),
                position=engine.Tensor.from_dlpack(step.position),
            )
            self.metadata = self.denoiser.metadata(operands).to_device(self.npu)
            # The framework may overwrite the prompt between requests.
            self.prompt = step.condition.clone(), step.position
        return self.metadata

    def velocities(
        self, output: engine.diffusion.Output, step: Step
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert output.audio is not None, "an audio and video step returns both velocities"
        video = from_dlpack(output.video.to_host(self.npu))[step.selected]
        audio = from_dlpack(output.audio.to_host(self.npu))
        return torch.where(step.video_mask[:, None], video, 0.0), torch.where(
            step.audio_mask[:, None], audio, 0.0
        )


class TextEncoder(Adapter):
    """Expose the text-encoder entry points supported by its framework module."""

    def load_to_device(self) -> None:
        """The framework calls this before encoding; the engine streams its own layers."""

    @override
    def forward(self, input_ids: torch.Tensor, **media: object) -> torch.Tensor:
        if any(value is not None for value in media.values()):
            raise NotImplementedError(
                "the engine encodes text; image and video inputs are not served"
            )
        return self.compute(input_ids.to(dtype=torch.int32).reshape(-1).contiguous())

    def encode_ids(self, input_ids: torch.Tensor, **media: object) -> torch.Tensor:
        return self.forward(input_ids, **media)


class VideoVae(Adapter):
    """Expose the video decoder entry point supported by its framework module."""

    @override
    def forward(
        self, z: torch.Tensor, frame_num: int | None = None, process_image: bool = False
    ) -> torch.Tensor:
        if process_image:
            raise NotImplementedError("image decoding is not supported")
        if frame_num is None:
            return self.compute(z)
        if not 1 <= frame_num <= FRAMES:
            raise ValueError(f"video frame_num must be in 1..={FRAMES}")
        return self.compute(z)[:, :, -frame_num:].contiguous()

    def decode_base(
        self, z: torch.Tensor, frame_num: int | None = None, process_image: bool = False
    ) -> torch.Tensor:
        return self.forward(z, frame_num, process_image)


class ChunkedVideoVae(Adapter):
    """Publish engine-decoded frames through the framework's normalized chunk contract."""

    def decode_with_chunks(
        self, z: torch.Tensor, *, on_chunk: Callable[[torch.Tensor], None]
    ) -> None:
        # The wrapper reaches the inner engine adapter; views chunk its frames without a copy.
        inner = cast("nn.Module", self.skeleton)
        frames = cast("Callable[[torch.Tensor], torch.Tensor]", inner.decode_latent)(z)
        if frames.numel():
            for chunk in frames.split(CHUNK_FRAMES, dim=2):
                on_chunk(chunk)


class AudioVae(Adapter):
    """Expose the audio decoder entry point supported by its framework module."""

    @override
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.compute(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward(z)


# The adapter of each component's architecture, by its `model_index.json` name.
ADAPTERS: Final[Mapping[str, type[Adapter]]] = {
    "transformer": Transformer,
    "text_encoder": TextEncoder,
    "video_vae": VideoVae,
    "audio_vae": AudioVae,
}


def skeleton(from_pretrained: Callable[[str], nn.Module], path: str, /) -> nn.Module:
    """Run checkpoint code that builds a module, on meta tensors and without reading weights."""
    # TODO(upstream): checkpoint `from_pretrained` reads every weight with no option to skip them;
    # the constructor argument named in `construct` would leave this code unused.

    def shapes(
        filename: str | os.PathLike[str], device: str | int = "cpu"
    ) -> dict[str, torch.Tensor]:
        """`load_file` without the data: meta tensors of the stored shapes, enough for a strict
        load."""
        del device
        with safetensors.safe_open(filename, framework="pt") as file:
            return {
                key: torch.empty(file.get_slice(key).get_shape(), device="meta")
                for key in file.keys()
            }

    module = sys.modules[from_pretrained.__module__]
    # Checkpoint code reaches `load_file` through the safetensors module or its own import of it.
    imports = [name for name, value in vars(module).items() if value is load_file]
    with ExitStack() as stack:
        _ = stack.enter_context(torch.device("meta"))
        _ = stack.enter_context(patch.object(safetensors.torch, "load_file", shapes))
        for name in imports:
            _ = stack.enter_context(patch.object(module, name, shapes))
        built = from_pretrained(path)
    # The framework moves the module next, and meta tensors cannot move.
    for child in built.modules():
        for name, _ in [*child.named_parameters(recurse=False)]:
            child.register_parameter(name, None)
        for name, _ in [*child.named_buffers(recurse=False)]:
            child.register_buffer(name, None)
    return built
