"""Compose a framework pipeline whose architecture modules compute through engine components."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import partial
from pathlib import Path
from typing import ClassVar, Final, Protocol, cast, runtime_checkable

import safetensors
import safetensors.torch
import torch
from pydantic import BaseModel, ConfigDict
from safetensors.torch import load_file
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from typing_extensions import override
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.offloader.module_collector import ModuleDiscovery
from vllm_omni.diffusion.registry import initialize_model

import furiosa_opt_models as engine
from furiosa_opt_vllm.diffusion.inputs import FRAMES, Conditioning, transformer_inputs

# The usual H3 mux batch, which bounds each transfer to the video encoder.
CHUNK_FRAMES: Final = 17


class Component(Protocol):
    """An engine component, which runs device operands on a device to device outputs."""

    @property
    def forward(
        self,
    ) -> Callable[..., engine.Tensor[engine.device.Dram] | engine.diffusion.Output]: ...


class Pretrained(Protocol):
    """Checkpoint code that builds a component and reads its weights."""

    @classmethod
    def from_pretrained(cls, path: str, /) -> nn.Module: ...


@runtime_checkable
class LatentDecoder(Protocol):
    """A framework wrapper that denormalizes latents, decodes them and restores pixels."""

    def decode_latent(self, z: torch.Tensor, /) -> torch.Tensor: ...


class Config(BaseModel):
    """The part of a component's `config.json` that names the checkpoint code building it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    auto_map: dict[str, str] = {}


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
        output = self.component.forward(
            self.npu, engine.Tensor.from_dlpack(operand).to_device(self.npu)
        )
        assert isinstance(output, engine.Tensor), "only a denoiser returns several outputs"
        return torch.from_dlpack(output.to_host(self.npu))

    # The engine answers architecture calls; the skeleton keeps host state such as a processor.
    @override
    def __getattr__(self, name: str) -> nn.Module | torch.Tensor:
        try:
            return super().__getattr__(name)
        except AttributeError:
            owner = self.component if hasattr(self.component, name) else self.skeleton
            return getattr(owner, name)


class TextEncoderAdapter(Adapter):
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


class VideoDecoderAdapter(Adapter):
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


class ChunkedVideoDecoderAdapter(Adapter):
    """Publish engine-decoded frames through the framework's normalized chunk contract."""

    def decode_with_chunks(
        self, z: torch.Tensor, *, on_chunk: Callable[[torch.Tensor], None]
    ) -> None:
        # The wrapper reaches the inner engine adapter; views chunk its frames without a copy.
        assert isinstance(self.skeleton, LatentDecoder)
        frames = self.skeleton.decode_latent(z)
        if frames.numel():
            for chunk in frames.split(CHUNK_FRAMES, dim=2):
                on_chunk(chunk)


class AudioDecoderAdapter(Adapter):
    """Expose the audio decoder entry point supported by its framework module."""

    @override
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.compute(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward(z)


class TransformerAdapter(Adapter):
    """Expose the denoiser call contract supported by its framework module."""

    def __init__(self, component: Component, skeleton: nn.Module, npu: engine.Device) -> None:
        super().__init__(component, skeleton, npu)
        self.conditioning: Conditioning = Conditioning()

    @property
    def denoiser(self) -> engine.diffusion.Denoiser[engine.device.Dram]:
        assert isinstance(self.component, engine.diffusion.Denoiser)
        return self.component

    @override
    def forward(self, **call: object) -> tuple[torch.Tensor, torch.Tensor]:
        step = transformer_inputs(**call)
        metadata = self.conditioning.prepare(step, self.denoiser, self.npu)
        output = self.denoiser.forward(self.npu, step.to_device(self.npu), metadata)
        return step.select(output, self.npu)


# The adapter of each component's architecture, by its `model_index.json` name.
ADAPTERS: Final[Mapping[str, type[Adapter]]] = {
    "text_encoder": TextEncoderAdapter,
    "transformer": TransformerAdapter,
    "video_vae": VideoDecoderAdapter,
    "audio_vae": AudioDecoderAdapter,
}


def construct(od_config: OmniDiffusionConfig, directory: Path, names: Iterable[str]) -> nn.Module:
    """Build the registry's pipeline of `directory` on meta tensors, the module of each component
    in `names`, by its `model_index.json` name, without its weights. Keep framework model
    resolution on this local directory without changing the caller's configuration."""
    # TODO(upstream): pipelines take no prebuilt components; a component argument to their
    # constructor would replace this build-then-swap, the checkpoint-code stand-in and the check.
    with ExitStack() as stack:
        for name in names:
            path = directory / name
            config = Config.model_validate_json((path / "config.json").read_bytes())
            reference = config.auto_map.get("AutoModel")
            if reference is None:
                continue
            if not od_config.trust_remote_code:
                raise ValueError(f"building {path} runs checkpoint code; pass trust_remote_code")
            remote = cast("type[Pretrained]", get_class_from_dynamic_module(reference, str(path)))
            _ = stack.enter_context(
                replaced(remote, "from_pretrained", partial(skeleton, remote.from_pretrained))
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
            replace(wrapper, ChunkedVideoDecoderAdapter(component, wrapper, npu))
    sources.clear()
    return pipeline


@contextmanager
def replaced(owner: object, name: str, value: object) -> Generator[None]:
    """Set `owner`'s attribute `name` to `value` until exit; an inherited one is inherited again."""
    own = {name: vars(owner)[name]} if name in vars(owner) else {}
    setattr(owner, name, value)
    try:
        yield
    finally:
        delattr(owner, name)
        for original in own.values():
            setattr(owner, name, original)


def skeleton(from_pretrained: Callable[[str], nn.Module], path: str, /) -> nn.Module:
    """Run checkpoint code that builds a module, on meta tensors and without reading weights."""
    # TODO(upstream): checkpoint `from_pretrained` reads every weight with no option to skip them;
    # the constructor argument named in `construct` would leave this code unused.
    module = sys.modules[from_pretrained.__module__]
    # Checkpoint code reaches `load_file` through the safetensors module or its own import of it.
    imports = [name for name, value in vars(module).items() if value is load_file]
    with ExitStack() as stack:
        _ = stack.enter_context(torch.device("meta"))
        _ = stack.enter_context(replaced(safetensors.torch, "load_file", shapes))
        for name in imports:
            _ = stack.enter_context(replaced(module, name, shapes))
        built = from_pretrained(path)
    # The framework moves the module next, and meta tensors cannot move.
    for child in built.modules():
        for name, _ in [*child.named_parameters(recurse=False)]:
            child.register_parameter(name, None)
        for name, _ in [*child.named_buffers(recurse=False)]:
            child.register_buffer(name, None)
    return built


def shapes(filename: str | os.PathLike[str], device: str | int = "cpu") -> dict[str, torch.Tensor]:
    """`load_file` without the data: meta tensors of the stored shapes, enough for a strict load."""
    del device
    with safetensors.safe_open(filename, framework="pt") as file:
        return {
            key: torch.empty(file.get_slice(key).get_shape(), device="meta") for key in file.keys()
        }
