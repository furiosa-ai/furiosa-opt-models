"""CPU-only contracts of the installed `furiosa_opt_engine` Python wheel."""

from __future__ import annotations

import furiosa_opt_engine as engine


def test_engine_wheel_exports_public_api() -> None:
    """The installed wheel exposes its top-level loading and placement types."""
    for name in ("Checkpoint", "Device", "LoadOptions", "Placement"):
        assert hasattr(engine, name), f"missing export {name}"
    options = engine.LoadOptions()
    assert isinstance(options, engine.LoadOptions)
