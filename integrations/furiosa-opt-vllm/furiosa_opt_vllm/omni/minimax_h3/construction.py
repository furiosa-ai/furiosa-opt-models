"""Construct framework tokenizer/processor skeletons without loading model weights."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from copy import copy
from functools import partial
from pathlib import Path
from typing import ClassVar, Protocol, cast
from unittest.mock import patch

import safetensors
import safetensors.torch
import torch
from pydantic import BaseModel, ConfigDict
from safetensors.torch import load_file
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.registry import initialize_model


class Pretrained(Protocol):
    """Checkpoint code that builds a component and reads its weights."""

    @classmethod
    def from_pretrained(cls, path: str, /) -> nn.Module: ...


class Config(BaseModel):
    """The part of a component's `config.json` that names the checkpoint code building it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    auto_map: dict[str, str] = {}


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
                patch.object(remote, "from_pretrained", partial(skeleton, remote.from_pretrained))
            )
        _ = stack.enter_context(torch.device("meta"))
        resolved = copy(od_config)
        resolved.model = str(directory)
        return initialize_model(resolved)


def skeleton(from_pretrained: Callable[[str], nn.Module], path: str, /) -> nn.Module:
    """Run checkpoint code that builds a module, on meta tensors and without reading weights."""
    # TODO(upstream): checkpoint `from_pretrained` reads every weight with no option to skip them;
    # the constructor argument named in `construct` would leave this code unused.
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


def shapes(filename: str | os.PathLike[str], device: str | int = "cpu") -> dict[str, torch.Tensor]:
    """`load_file` without the data: meta tensors of the stored shapes, enough for a strict load."""
    del device
    with safetensors.safe_open(filename, framework="pt") as file:
        return {
            key: torch.empty(file.get_slice(key).get_shape(), device="meta") for key in file.keys()
        }
