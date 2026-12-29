"""Module entry point for `python -m furiosa_opt_scheduler.cli`."""

from __future__ import annotations

import sys

from . import main

__all__ = ["main"]

if __name__ == "__main__":
    sys.exit(main())
