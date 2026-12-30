"""One minimal FL2VA request and generated-media contract for both frontend suites."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.integrations.conftest import Inventory

PROFILE = (768, 1344, 124)
FPS = 24
JIT_SCRIPT_DEPRECATION = (
    r"ignore:^`torch\.jit\.script` is deprecated\. "
    r"Please switch to `torch\.compile` or `torch\.export`\.$:DeprecationWarning"
)


def checkpoint(selected: Path) -> Path:
    index = selected / "model_index.json"
    release = json.loads(index.read_text()).get("_minimax_h3") if index.is_file() else None
    path = selected if isinstance(release, dict) else selected / "FL2VA"
    if not path.is_dir():
        pytest.fail(f"FL2VA checkpoint directory missing at {path}", pytrace=False)
    revision = Inventory.load().revisions["MiniMaxAI/MiniMax-H3"]
    for parent in (path, *path.parents):
        if parent.parent.name == "snapshots" and parent.name != revision:
            pytest.fail("local H3 snapshot revision differs from the pinned profile", pytrace=False)
    return path


def t2va_request() -> dict[str, Any]:
    return {
        "prompt": "A paper lantern floats over a quiet lake at dusk.",
        "task": "t2va",
        "conditions": [],
        "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5.0},
        "num_inference_steps": 50,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "seed": 424242424251,
    }


def assert_generated_media(path: Path) -> None:
    """Read container metadata, without decoding frames or introducing a numerical oracle."""
    import av

    assert path.is_file() and path.stat().st_size > 0
    with av.open(str(path)) as media:
        assert len(media.streams.video) == 1 and len(media.streams.audio) == 1
        video = media.streams.video[0]
        assert (video.height, video.width, video.frames) == PROFILE
        assert video.average_rate == FPS
        audio = media.streams.audio[0]
        assert audio.sample_rate == 32_000 and audio.channels == 2
        assert audio.duration is not None and audio.time_base is not None
        assert audio.duration * audio.time_base * audio.sample_rate == 165600
