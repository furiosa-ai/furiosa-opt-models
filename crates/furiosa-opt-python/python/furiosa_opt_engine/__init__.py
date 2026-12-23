"""Load checkpoints onto a device and call their computations from Python."""

import importlib

from ._native import *  # noqa: F403
from ._native import __all__ as __all__

# Bind the package ahead of `_native.diffusion` so subpackage imports keep `__path__`.
diffusion = importlib.import_module(f"{__name__}.diffusion")
