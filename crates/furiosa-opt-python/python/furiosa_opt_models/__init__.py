"""Load checkpoints onto a device and call their computations from Python."""

import os
from dataclasses import dataclass
from typing import Any, TypeAlias

from typing_extensions import TypeVar

from ._native import *  # noqa: F403
from ._native import (
    Audio,
    CausalLM,
    Classifier,
    Decoder,
    Diffusion,
    Tensor,
    Vision,
    checkpoint,
    device,
    host,
)
from ._native import __all__ as _exports
from ._native import (
    _common as _common,
)

__all__ = [*_exports, "Checkpoint", "Model"]

_M = TypeVar("_M", default=device.Dram)

# Any model root, in the memory `_M`.
Model: TypeAlias = (
    Audio[_M] | CausalLM[_M] | Classifier[_M] | Decoder[_M] | Diffusion[_M] | Vision[_M]
)


@dataclass
class Checkpoint:
    """The configs and stored tensors of one model or pipeline, as plain data: each JSON document by
    its file's path in the checkpoint, such as `config.json`, and each tensor by name.
    """

    configs: dict[str, Any]
    tensors: dict[str, Tensor[host.Storage]]

    @classmethod
    def open(cls, directory: str | os.PathLike[str]) -> "Checkpoint":
        """The checkpoint of a model's or a pipeline's `directory`: its `checkpoint.configs` and
        `checkpoint.tensors`.

        Raises:
            ValueError: A file is malformed, or two files hold one tensor.
            OSError: The directory or a file cannot be read.
        """
        return cls(checkpoint.configs(directory), checkpoint.tensors(directory))

    def read(self) -> "Checkpoint":
        """This checkpoint with every tensor copied into host memory, where neither the page cache's
        eviction nor a later change to its files reaches them.
        """
        tensors = {name: tensor.detach() for name, tensor in self.tensors.items()}
        return Checkpoint(dict(self.configs), tensors)
