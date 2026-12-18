"""Registered logits selection precedes any device or weight allocation."""

from types import SimpleNamespace

import pytest

import furiosa_opt_engine as engine
from furiosa_opt_engine.frontend import prefer_logits
from furiosa_opt_vllm import decoder


@pytest.mark.parametrize("registered", [True, False], ids=["logits", "token-only"])
def test_generation_selects_registered_logits_or_keeps_token_fallback(
    monkeypatch: pytest.MonkeyPatch, registered: bool
) -> None:
    class Model:
        window = 32

        def __init__(self, checkpoint, *, output=engine.decoder.Output.TOKENS, **options):
            if output == engine.decoder.Output.LOGITS and not registered:
                raise NotImplementedError("unregistered output")
            self.output = output

        def load(self, checkpoint, device):
            return object()

    monkeypatch.setattr(engine, "Decoder", Model)
    monkeypatch.setattr(engine, "Device", lambda _: object())
    monkeypatch.setattr(engine, "Placement", lambda *_: object())
    monkeypatch.setattr(decoder, "decoder_options", lambda _: {})
    monkeypatch.setattr(
        decoder.checkpoint, "located", lambda *_: SimpleNamespace(mapped=lambda: object())
    )
    monkeypatch.setattr(
        decoder.current_platform, "device_id_to_physical_device_id", lambda rank: rank
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="generate",
            enable_sleep_mode=False,
            max_model_len=16,
            get_vocab_size=lambda: 8,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        load_config=SimpleNamespace(download_dir=None),
    )
    loaded = decoder.Decoder.load(config)
    assert loaded.model.output == (
        engine.decoder.Output.LOGITS if registered else engine.decoder.Output.TOKENS
    )


def test_logits_selection_preserves_default_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def invalid(*args, **kwargs):
        raise ValueError("invalid checkpoint")

    monkeypatch.setattr(engine, "Decoder", invalid)
    with pytest.raises(ValueError, match="invalid checkpoint"):
        prefer_logits(object())
