"""Load checkpoints onto a device and call their computations from Python."""

from . import diffusion as diffusion
from ._native import *  # noqa: F403
from ._native import __all__ as _native_all

# PyO3 lists its private backing module in __all__. Export the public Python
# package in its place; this changes import * only, not native class attributes.
__all__ = [name for name in _native_all if name != "_diffusion"] + ["diffusion"]
