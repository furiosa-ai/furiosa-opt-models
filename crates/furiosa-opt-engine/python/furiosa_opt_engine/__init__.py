"""Load checkpoints onto a device and call their computations from Python."""

from importlib import import_module as _import_module

from ._native import *  # noqa: F403
from ._native import __all__ as __all__

# The Python helper module wraps the same-named native input types module.
encoder = _import_module(".encoder", __name__)
