"""Device contracts executed on leased RNGD hardware (`tests/npu/`)."""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="design skeleton")
def test_device_parity_floor_soundness_and_window_refutation() -> None:
    """Compiled `forward::<Eval>` passes oracle parity, `floor <= measure`, and window checks."""
