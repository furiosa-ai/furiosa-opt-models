"""Load checkpoints onto a device and call their computations from Python."""

from typing import TypeAlias

from typing_extensions import TypeVar

from ._native import *  # noqa: F403
from ._native import Audio, CausalLM, Classifier, Decoder, Diffusion, Vision, device
from ._native import __all__ as _exports

# isort: split
# `_checkpoint` imports the native classes from this package, so it comes after them.
from ._checkpoint import Checkpoint

__all__ = [*_exports, "Checkpoint", "Model"]

_M = TypeVar("_M", default=device.Dram)

# Any model root, in the memory `_M`.
Model: TypeAlias = (
    Audio[_M] | CausalLM[_M] | Classifier[_M] | Decoder[_M] | Diffusion[_M] | Vision[_M]
)
