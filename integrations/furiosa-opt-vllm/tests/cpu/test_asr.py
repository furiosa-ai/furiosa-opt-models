"""CPU unit tests for Qwen3-ASR dual-mode serving profiles, mel helpers, and router."""

from __future__ import annotations

from pathlib import Path

import yaml

from furiosa_opt_vllm.omni.asr_mel import (
    SUPPORTED_LANGUAGES,
    audio_rows_for_frames,
    strip_asr_prefix,
)
from furiosa_opt_vllm.omni.asr_router import AsrRouterApp
from furiosa_opt_vllm.omni.asr_server import DEPLOY_PROFILES

_DEPLOY_DIR = Path(__file__).resolve().parents[2] / "furiosa_opt_vllm" / "omni" / "deploy"


def test_audio_rows_for_frames() -> None:
    assert audio_rows_for_frames(0) == 0
    assert audio_rows_for_frames(1) == 1
    assert audio_rows_for_frames(100) == 13
    assert audio_rows_for_frames(800) == 104
    assert audio_rows_for_frames(964) == 125


def test_strip_asr_prefix_and_languages() -> None:
    assert SUPPORTED_LANGUAGES["en"] == "English"
    assert strip_asr_prefix("language English<asr_text>hello world") == "hello world"
    assert strip_asr_prefix("plain transcript") == "plain transcript"


def test_deploy_profiles_match_yaml() -> None:
    pairs = [
        ("streaming", _DEPLOY_DIR / "qwen3_asr_streaming.yaml"),
        ("max_throughput", _DEPLOY_DIR / "qwen3_asr_throughput.yaml"),
    ]
    for name, path in pairs:
        cfg = yaml.safe_load(path.read_text())
        prof = DEPLOY_PROFILES[name]
        assert cfg["mode"] == prof.name
        assert cfg["max_batch_per_chip"] == prof.max_batch_per_chip
        assert cfg["prefill_row_budget"] == prof.prefill_row_budget
        assert cfg["max_admit_windows"] == prof.max_admit_windows
        assert cfg["coalesce_defer_steps"] == prof.coalesce_defer_steps
        assert cfg["enable_prefix_caching"] is False


def test_router_least_in_flight_selection() -> None:
    router = AsrRouterApp(["http://127.0.0.1:8201", "http://127.0.0.1:8202"])
    w1 = router._pick_worker()
    w2 = router._pick_worker()
    assert w1.url != w2.url
    assert w1.in_flight == 1 and w2.in_flight == 1
    w1.in_flight -= 1
    w3 = router._pick_worker()
    assert w3.url == w1.url
