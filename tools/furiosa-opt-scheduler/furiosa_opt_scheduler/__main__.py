"""Module entrypoint for `python -m furiosa_opt_scheduler`."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
