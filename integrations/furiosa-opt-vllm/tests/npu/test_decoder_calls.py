"""Decoder call preparation preserves the native model's metadata and kept output rows."""

from __future__ import annotations

import pytest
from integrations.conftest import INVENTORY, Device

import furiosa_opt_models as engine


def test_prepares_paged_metadata_like_the_model_interface() -> None:
    """One root compares both preparation paths with separate caches and the same Keep range."""
    checkpoint = engine.Checkpoint.open(INVENTORY.snapshot("Qwen/Qwen3-0.6B"))
    stored = engine.CausalLM(checkpoint)
    vocabulary = checkpoint.configs["config.json"]["vocab_size"]
    with Device.open(1) as chips:
        _compare_preparation(stored, vocabulary, chips.chips)


def _compare_preparation(
    stored: engine.CausalLM[engine.host.Storage], vocabulary: int, chips: tuple[int, ...]
) -> None:
    """Release the placed root and its buffers before the test releases its chip lease."""
    device = engine.Device(engine.Placement(chips, range(engine.Placement.PE_COUNT)))
    model = stored.to_device(device)
    (spec,) = model.spec.cache
    keep = engine.decoder.Keep.Range(1, 3)
    sequences = [(3, 0, [[0]], keep, None)]
    tokens = engine.decoder.Input.ids(
        engine.decoder_calls.upload_token_ids([1, 2, 3], vocabulary, device)
    )
    results = []
    for composed in [False, True]:
        cache = engine.decoder.Cache(spec, device, 1)
        metadata = (
            engine.decoder_calls.prepare_paged(model, device, sequences, [cache])
            if composed
            else model.metadata(
                [engine.decoder.Sequence(3, 0, [engine.decoder.cache.Table.Paged([0])], keep=keep)],
                [cache],
            ).to_device(device)
        )
        results.append(model.forward(device, tokens, metadata, [cache]).to_host(device).numpy())
    assert results[0].shape == results[1].shape == (2,)
    assert results[0].tolist() == results[1].tolist()
    with pytest.raises(TypeError, match=r"not in device\.Dram"):
        _ = engine.decoder_calls.prepare_paged(stored, device, sequences, [cache])
