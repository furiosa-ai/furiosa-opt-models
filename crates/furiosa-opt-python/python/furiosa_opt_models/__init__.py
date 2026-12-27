"""Load checkpoints onto a device and call their computations from Python."""

import importlib
import os
from dataclasses import dataclass
from typing import Any

from ._native import *  # noqa: F403
from ._native import Tensor, _checkpoint_from_dir, host
from ._native import __all__ as _exports

__all__ = [*_exports, "Checkpoint"]

# Bind the package ahead of `_native.diffusion` so subpackage imports keep `__path__`.
diffusion = importlib.import_module(f"{__name__}.diffusion")


@dataclass
class Checkpoint:
    """The config and stored tensors of one model or pipeline, as plain data."""

    config: dict[str, Any]
    tensors: dict[str, Tensor[host.Storage]]

    @classmethod
    def from_dir(cls, path: str | os.PathLike[str]) -> "Checkpoint":
        """The checkpoint of a model's or a pipeline's directory `path`, its tensors mapped; a model
        without `config.json` has an empty config.

        Raises:
            ValueError: A file is malformed, or two files hold one tensor.
            OSError: A file cannot be read.
        """
        config, tensors = _checkpoint_from_dir(path)
        return cls(config or {}, tensors)

    def read(self) -> "Checkpoint":
        """This checkpoint with every tensor copied into host memory, where neither the page cache's
        eviction nor a later change to its files reaches them.
        """
        tensors = {name: tensor.detach() for name, tensor in self.tensors.items()}
        return Checkpoint(dict(self.config), tensors)
