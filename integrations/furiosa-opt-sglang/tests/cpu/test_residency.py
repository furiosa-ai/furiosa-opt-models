"""Reloading maps its checkpoint once, then reads or loads that engine source."""

from types import SimpleNamespace

import pytest

from furiosa_opt_sglang import residency
from furiosa_opt_sglang.decoder import Decoder, Location
from furiosa_opt_sglang.generation.model import Model


@pytest.mark.parametrize("backup", [False, True], ids=["files", "host-copy"])
def test_reload_uses_the_mapped_engine_checkpoint(
    monkeypatch: pytest.MonkeyPatch, backup: bool
) -> None:
    """Both reload paths unwrap the mapped source before reading or loading it."""
    host_copy = object()

    class Checkpoint:
        def __init__(self, directory: str, *, config: object) -> None:
            self.directory = directory
            self.config = config

        def read(self) -> object:
            return host_copy

    class Cache:
        pass

    monkeypatch.setattr(residency.engine, "Checkpoint", Checkpoint)
    monkeypatch.setattr(residency, "Cache", Cache)
    loaded_model = object()
    received: list[object] = []

    class Options:
        def load(self, checkpoint: object, _device: object) -> object:
            received.append(checkpoint)
            return loaded_model

    device = SimpleNamespace(synchronize=lambda: None)
    decoder = Decoder(
        model=object(),
        copy=object() if backup else None,
        checkpoint=Location("/checkpoint", None),
        options=Options(),
        device=device,
        vocabulary=1,
        pool=object(),
        layers=range(1),
    )
    module = SimpleNamespace(loaded=Model(core=decoder, pooler=None, cache=Cache()), asleep={})

    residency.reload(module)

    if backup:
        assert received == [host_copy]
    else:
        assert len(received) == 1
        assert isinstance(received[0], Checkpoint)
        assert received[0].directory == "/checkpoint"
        assert received[0].config is None
    assert module.loaded.core.model is loaded_model
    assert module.loaded.core.copy is (host_copy if backup else None)
