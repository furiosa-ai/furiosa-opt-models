import gc
import weakref
from types import SimpleNamespace

import pytest

import furiosa_opt_engine as engine
from furiosa_opt_vllm import decoder


def test_window_refusal_releases_loaded_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeping a startup refusal traceback does not reserve the loaded device for later requests."""

    class Device:
        def __init__(self, placement):
            devices.append(weakref.ref(self))

    class Model:
        output = engine.decoder.Output.TOKENS
        window = 16

        def __init__(self, device):
            self.device = device

    devices = []
    location = SimpleNamespace(mapped=lambda: object())
    options = SimpleNamespace(load=lambda checkpoint, device: Model(device))
    monkeypatch.setattr(engine, "Device", Device)
    monkeypatch.setattr(engine, "Decoder", Model)
    monkeypatch.setattr(engine, "Placement", lambda *args: None)
    monkeypatch.setattr(decoder, "options", lambda config: options)
    monkeypatch.setattr(decoder, "prefer_logits", lambda options, checkpoint: options)
    monkeypatch.setattr(decoder.checkpoint, "located", lambda *args: location)
    monkeypatch.setattr(
        decoder.current_platform, "device_id_to_physical_device_id", lambda rank: rank
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="generate",
            enable_sleep_mode=False,
            max_model_len=17,
            get_vocab_size=lambda: 32,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        load_config=SimpleNamespace(download_dir=None),
    )
    with pytest.raises(decoder.Refused) as retained_error:
        decoder.Decoder.load(config)
    assert retained_error.value.option == "max_model_len"
    gc.collect()
    assert len(devices) == 1
    assert all(device() is None for device in devices)


@pytest.mark.parametrize("registered", [True, False], ids=["logits", "token-only"])
def test_speculative_target_selects_registered_logits_or_keeps_token_fallback(
    monkeypatch: pytest.MonkeyPatch, registered: bool
) -> None:
    """Speculative targets retain the vocabulary output required by non-greedy rejection."""

    class Device:
        def __init__(self, _placement: object) -> None:
            pass

    class Model:
        window = 32

        def __init__(self, device: object, output: object) -> None:
            self.device, self.output = device, output

    class Options:
        def __init__(self, output: object) -> None:
            self.selected = output

        def output(self, output: object) -> "Options":
            return Options(output)

        def parse(self, _checkpoint: object) -> None:
            if self.selected == engine.decoder.Output.LOGITS and not registered:
                raise NotImplementedError("unregistered output")

        def load(self, _checkpoint: object, device: object) -> Model:
            return Model(device, self.selected)

    monkeypatch.setattr(engine, "Device", Device)
    monkeypatch.setattr(engine, "Decoder", Model)
    monkeypatch.setattr(engine, "Placement", lambda *_args: None)
    monkeypatch.setattr(decoder, "options", lambda _: Options(engine.decoder.Output.TOKENS))
    monkeypatch.setattr(
        decoder.checkpoint, "located", lambda *_args: SimpleNamespace(mapped=lambda: object())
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
        speculative_config=object(),
    )
    loaded = decoder.Decoder.load(config)
    assert loaded.model.output == (
        engine.decoder.Output.LOGITS if registered else engine.decoder.Output.TOKENS
    )
