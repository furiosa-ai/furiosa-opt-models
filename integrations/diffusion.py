"""Capture the native adapter's typed request boundary without loading model weights."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


@dataclass(frozen=True)
class CapturedRequest:
    kind: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


def capture_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    import furiosa_opt_engine as engine

    def h3(*args: Any, **kwargs: Any) -> CapturedRequest:
        return CapturedRequest("h3", args, kwargs)

    def wan(*args: Any, **kwargs: Any) -> CapturedRequest:
        return CapturedRequest("wan", args, kwargs)

    monkeypatch.setattr(engine.diffusion, "GenerationRequest", SimpleNamespace(h3=h3, wan=wan))


def canonical_video(rgb: np.ndarray) -> np.ndarray:
    return np.moveaxis((rgb + np.float32(1)) / np.float32(2), -1, 0)[None]
