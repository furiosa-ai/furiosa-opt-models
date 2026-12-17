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
    monkeypatch.setattr(decoder.checkpoint, "located", lambda *args: location)
    monkeypatch.setattr(
        decoder.current_platform, "device_id_to_physical_device_id", lambda rank: rank
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            enable_sleep_mode=False, max_model_len=17, get_vocab_size=lambda: 32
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
