"""Compose a framework pipeline whose architecture modules compute through engine components."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import ContextVar
from copy import copy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, TypeAlias, final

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
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

import furiosa_opt_models as engine
from furiosa_opt_vllm.diffusion.minimax_h3 import FRAMES, Step, text_ids
from furiosa_opt_vllm.diffusion.minimax_h3.config import directory, fetch, verify

if TYPE_CHECKING:
    Component: TypeAlias = (
        engine.diffusion.Text[engine.device.Dram]
        | engine.diffusion.Vae[engine.device.Dram]
        | engine.diffusion.Denoiser[engine.device.Dram]
    )

# The usual H3 mux batch, which bounds each transfer to the video encoder.
CHUNK_FRAMES: Final = 17
_PREDECODED: ContextVar[Any] = ContextVar("furiosa_opt_h3_predecoded", default=None)


@contextmanager
def predecoded(outputs: tuple[Any, ...], device: Any) -> Generator[None, None, None]:
    """Let the current request's post-decode call consume its HBM VAE outputs."""
    token = _PREDECODED.set((outputs, device))
    try:
        yield
    finally:
        _PREDECODED.reset(token)


def _read_predecoded(index: int) -> torch.Tensor:
    current = _PREDECODED.get()
    if current is None:
        raise RuntimeError("MiniMax H3 VAE decode requires HBM outputs from the request session")
    outputs, device = current
    return torch.from_dlpack(outputs[index].to_host(device))


@final
class Runner(DiffusionModelRunner):
    @override
    def load_model(
        self,
        memory_pool_context_fn: Callable[..., AbstractContextManager[object]] | None = None,
        load_format: str = "default",
        custom_pipeline_name: str | None = None,
    ) -> None:
        if load_format != "default" or custom_pipeline_name is not None:
            raise ValueError(
                "a pipeline loads through the engine, without a load format or custom pipeline"
            )
        super().load_model(memory_pool_context_fn, "custom_pipeline", f"{__name__}.build")
        if self.od_config.cache_backend == "tea_cache":
            from furiosa_opt_vllm.diffusion.minimax_h3.teacache import adopt

            assert isinstance(self.pipeline, nn.Module)
            adopt(self.pipeline)

    @override
    def _cleanup_finished_step_requests(self, scheduler_output: Any) -> None:
        from furiosa_opt_vllm.diffusion.minimax_h3.session import close_state

        for request_id in scheduler_output.finished_req_ids:
            state = self.state_cache.get(request_id)
            if state is not None:
                close_state(state)
        super()._cleanup_finished_step_requests(scheduler_output)


def build(*, od_config: OmniDiffusionConfig) -> nn.Module:
    if od_config.model_class_name != "MiniMaxH3Pipeline":
        raise NotImplementedError(
            f"{od_config.model_class_name}: unsupported, no model of this kind is implemented"
        )
    verify(od_config)
    path = directory(od_config)
    configs = engine.checkpoint.configs(path)
    # Preserve the engine's architecture refusal before fetching weights.
    _ = engine.Diffusion(engine.Checkpoint(configs, {}))
    fetch(od_config, path)
    model = engine.Diffusion(engine.Checkpoint(configs, engine.checkpoint.tensors(path)))
    served = [name for name in ADAPTERS if od_config.model_loaded.get(name, True)]
    registered = construct(od_config, path, served)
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


def to_device(values: torch.Tensor, device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    return engine.Tensor.from_dlpack(values).to_device(device)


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

    # The engine answers architecture calls; the skeleton keeps host state such as a processor.
    @override
    def __getattr__(self, name: str) -> nn.Module | torch.Tensor:
        try:
            return super().__getattr__(name)
        except AttributeError:
            owner = self.component if hasattr(self.component, name) else self.skeleton
            return getattr(owner, name)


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
        tokens = to_device(text_ids(input_ids), self.npu)
        output = self.component.forward(self.npu, tokens)
        if output.dtype != "bfloat16":
            raise ValueError(f"H3 text encoder returned {output.dtype}, expected bfloat16")
        from furiosa_opt_vllm.diffusion.minimax_h3.session import record_condition

        record_condition(output)
        # The pinned framework requires a host tensor in its generic conditioning container, but
        # the adapter consumes the explicit HBM condition in H3RequestState. This zero-valued
        # shape carrier is not used as model input and is never mistaken for an HBM handle.
        return torch.zeros(tuple(output.shape), dtype=torch.bfloat16, device="cpu")

    def encode_ids(self, input_ids: torch.Tensor, **media: object) -> torch.Tensor:
        return self.forward(input_ids, **media)


class VideoDecoder(Adapter):
    """Expose the video decoder entry point supported by its framework module."""

    @override
    def forward(
        self, z: torch.Tensor, frame_num: int | None = None, process_image: bool = False
    ) -> torch.Tensor:
        if process_image:
            raise NotImplementedError("image decoding is not supported")
        output = _read_predecoded(0)
        if frame_num is None:
            return output
        if not 1 <= frame_num <= FRAMES:
            raise ValueError(f"video frame_num must be in 1..={FRAMES}")
        return output[:, :, -frame_num:].contiguous()

    def decode_base(
        self, z: torch.Tensor, frame_num: int | None = None, process_image: bool = False
    ) -> torch.Tensor:
        return self.forward(z, frame_num, process_image)


class ChunkedVideoDecoder(Adapter):
    """Publish engine-decoded frames through the framework's normalized chunk contract."""

    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        output = _read_predecoded(0)
        if output.dtype == torch.uint8:
            return self.skeleton._normalize_decoded_frames(output)
        output = self.skeleton._revert_decoded_inplace(output)
        return self.skeleton._normalize_decoded_frames(output)

    def decode_with_chunks(
        self, z: torch.Tensor, *, on_chunk: Callable[[torch.Tensor], None]
    ) -> None:
        # The wrapper reaches the inner engine adapter; views chunk its frames without a copy.
        frames = self.decode_latent(z)
        if frames.numel():
            for chunk in frames.split(CHUNK_FRAMES, dim=2):
                on_chunk(chunk)


class AudioDecoder(Adapter):
    """Expose the audio decoder entry point supported by its framework module."""

    @override
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return _read_predecoded(1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.forward(z)


class AudioVaeAdapter(Adapter):
    """Preserve the VAE wrapper's waveform layout around its engine-owned decoder."""

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        output = _read_predecoded(1)
        if output.ndim != 3 or output.shape[1] != 1:
            raise ValueError(f"unexpected decoded audio shape {tuple(output.shape)}")
        return output.permute(1, 0, 2).contiguous().float()


class Transformer(Adapter):
    """Expose the denoiser call contract supported by its framework module."""

    def __init__(self, component: Component, skeleton: nn.Module, npu: engine.Device) -> None:
        super().__init__(component, skeleton, npu)
        self.session: Any | None = None
        self.h3_request: Any | None = None

    def for_request(self, session: Any, h3_request: Any) -> Transformer:
        """Isolate H3 metadata, condition, and device tensors on the request adapter."""
        if session is None:
            raise ValueError("MiniMax H3 request adapter requires a request session")
        adapter = Transformer(self.component, self.skeleton, self.npu)
        adapter.session = session
        adapter.h3_request = h3_request
        return adapter

    @property
    def denoiser(self) -> engine.diffusion.Denoiser[engine.device.Dram]:
        assert isinstance(self.component, engine.diffusion.Denoiser)
        return self.component

    @override
    def forward(self, **call: object) -> tuple[torch.Tensor, torch.Tensor]:
        step = Step.parse(**call)
        if self.session is None:
            raise RuntimeError("MiniMax H3 denoising requires a request-owned session")
        return self.session.step(self, step)

    def conditioning(self, step: Step) -> engine.diffusion.Metadata[engine.device.Dram]:
        if self.h3_request is None or self.h3_request.condition is None:
            raise RuntimeError("MiniMax H3 denoising requires request-owned HBM text conditioning")
        if (
            self.h3_request.metadata is None
            or self.h3_request.position is None
            or not torch.equal(self.h3_request.position, step.position)
        ):
            operands = engine.diffusion.Input(
                condition=self.h3_request.condition,
                position=engine.Tensor.from_dlpack(step.position),
            )
            self.h3_request.metadata = self.denoiser.metadata(operands).to_device(self.npu)
            self.h3_request.position = step.position.clone()
        return self.h3_request.metadata

    def close_request(self) -> None:
        """Release one request's HBM conditioning and cached metadata."""
        self.h3_request = None


def to_step(step: Step, device: engine.Device) -> engine.diffusion.Step:
    latent = engine.diffusion.Latent.audio_video(
        to_device(step.video, device), to_device(step.audio, device)
    )
    return engine.diffusion.Step(time=to_device(step.time, device), latent=latent)


# The adapter of each component's architecture, by its `model_index.json` name.
ADAPTERS: Final[Mapping[str, type[Adapter]]] = {
    "transformer": Transformer,
    "text_encoder": TextEncoder,
    "video_vae": VideoDecoder,
    "audio_vae": AudioDecoder,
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
            remote = get_class_from_dynamic_module(reference, str(path))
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
            replace(wrapper, ChunkedVideoDecoder(component, wrapper, npu))
        if (
            name == "audio_vae"
            and wrapper is not architecture
            and hasattr(wrapper, "decode_latent")
        ):
            # Apply only the framework output layout; the request session owns the HBM decode.
            replace(wrapper, AudioVaeAdapter(component, wrapper, npu))
    sources.clear()
    required_components = {"transformer", "text_encoder", "video_vae", "audio_vae"}
    missing = required_components - components.keys()
    if missing:
        raise ValueError(f"MiniMax H3 requires all components: {sorted(missing)}")
    from furiosa_opt_vllm.diffusion.minimax_h3.session import install

    install(pipeline)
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
