"""A failed load of an encoder-only instance leaves no encoder behind."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import furiosa_opt_models as engine
from furiosa_opt_vllm.bindings import POSITIONED
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.encoder.runner import Encoder


def test_keeps_no_encoder_of_a_failed_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """An audio encoder that does not load drops the vision encoder loaded before it, whose memory a
    retry needs."""

    def failing(_: object) -> None:
        raise RuntimeError("out of device memory")

    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "0")
    monkeypatch.setattr(engine, "Device", lambda placement: placement)
    monkeypatch.setattr(Source, "open", lambda _: engine.Checkpoint({}, {}))
    monkeypatch.setattr(
        engine, "Vision", lambda *_, chips: SimpleNamespace(to_device=lambda _: "loaded")
    )
    monkeypatch.setattr(engine, "Audio", lambda *_, chips: SimpleNamespace(to_device=failing))
    model = SimpleNamespace(
        architectures=[POSITIONED], model="checkpoint", revision=None, hf_overrides={}
    )
    encoder = Encoder(
        SimpleNamespace(model_config=model, load_config=SimpleNamespace(download_dir=None))
    )
    with pytest.raises(RuntimeError, match="out of device memory"):
        encoder.load_model()
    assert (encoder.vision, encoder.audio, encoder.device) == (None, None, None)
