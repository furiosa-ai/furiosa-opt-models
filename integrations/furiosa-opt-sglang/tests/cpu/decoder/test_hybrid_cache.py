"""The caches, tables and calls of a decoder with recurrent state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import furiosa_opt_models as engine
from furiosa_opt_sglang.checkpoint import Source
from furiosa_opt_sglang.decoder.cache import Cache, Pages
from furiosa_opt_sglang.decoder.inputs import Inputs, Token
from furiosa_opt_sglang.decoder.model import Decoder

PAGED = engine.decoder.cache.Spec.Paged([3, 7], 16, 4096)
RECURRENT = engine.decoder.cache.Spec.Recurrent([0, 1, 2, 4, 5, 6], 2048)


class Root:
    """An engine root of the caches `specs`."""

    def __init__(self, specs: list[engine.decoder.cache.Spec]) -> None:
        self.spec = SimpleNamespace(cache=specs)

    def to_device(self, _device: object) -> Root:
        return self


def load(specs: list[engine.decoder.cache.Spec]) -> Decoder:
    return Decoder.load(Root(specs), Source("/tmp", None, {}), object(), 8, options={})


def test_loads_recurrent_caches_beside_a_paged_one() -> None:
    decoder = load([PAGED, RECURRENT])
    assert (decoder.cache, decoder.recurrent) == (PAGED, (RECURRENT,))
    assert decoder.state_bytes == 6 * 2048
    sliding = engine.decoder.cache.Spec.Paged([0], 16, 64, engine.decoder.cache.Window.Sliding(128))
    for refused in ([RECURRENT], [sliding], [PAGED, PAGED]):
        with pytest.raises(NotImplementedError):
            _ = load(refused)


def test_releases_every_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pool holds pages for its tokens and an entry of state a request row, until released."""

    def allocate(spec: object, _device: object, count: int) -> tuple[object, int]:
        return spec, count

    monkeypatch.setattr(engine.decoder, "Cache", allocate)
    pages = Pages(PAGED, chips=2, dtype=torch.bfloat16, heads=2, width=128)
    pool = Cache(object(), pages, 64, (RECURRENT,), 17)
    assert pool.held == [(PAGED, 5), (RECURRENT, 17)]
    pool.release()
    with pytest.raises(RuntimeError):
        _ = pool.held
    pool.allocate()
    assert len(pool.held) == 2


def test_calls_with_the_state_of_each_request_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A request's row of the request table numbers its state, read once a token wrote it."""
    calls: list[list[engine.decoder.Sequence]] = []

    def metadata(sequences: list[engine.decoder.Sequence], _caches: object) -> SimpleNamespace:
        calls.append(sequences)
        return SimpleNamespace(to_device=lambda _device: None)

    monkeypatch.setattr(Token, "upload", lambda *_: None)
    monkeypatch.setattr(engine.decoder.Input, "ids", lambda _tokens: None, raising=False)
    decoder = SimpleNamespace(
        active=SimpleNamespace(metadata=metadata, forward=lambda *_: None),
        device=None,
        cache=PAGED,
        recurrent=(RECURRENT,),
        vocabulary=100,
    )
    table = torch.zeros(8, 32, dtype=torch.int64)
    table[7] = torch.arange(64, 96)
    runner = SimpleNamespace(
        model=SimpleNamespace(decoder=decoder, pool=SimpleNamespace(held=[])),
        req_to_token_pool=SimpleNamespace(req_to_token=table),
    )
    request = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=7))
    batch = SimpleNamespace(reqs=[request])
    for tokens, past in ((range(16), 0), ((16,), 16)):
        inputs = Inputs((tuple(tokens),), (past,))
        _ = inputs.forward(runner, batch, every=False, feed={})
    tables = engine.decoder.cache.Table
    (first,), (second,) = calls
    assert first.cache == [tables.Paged([4]), tables.Recurrent([7], read=None)]
    assert second.cache == [tables.Paged([4, 5]), tables.Recurrent([7], read=7)]


def test_sizes_the_index_keys_of_a_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """Indexed pages hold a key of the index for each token, and never move to the host."""
    spec = engine.decoder.cache.Spec.Paged([3], 16, 16 * (2 * 128 + 32) * 2)
    decoder = SimpleNamespace(
        cache=spec, model=SimpleNamespace(spec=SimpleNamespace(kv_cache="bfloat16", chips=2))
    )
    pages = Pages.parse(decoder, 1, 128, 32)
    with pytest.raises(ValueError, match="bytes a block"):
        _ = Pages.parse(decoder, 1, 128)
    monkeypatch.setattr(engine.decoder, "Cache", lambda *_: None)
    cache = Cache(object(), pages, 64)
    with pytest.raises(NotImplementedError, match="host memory"):
        _ = cache.get_cpu_copy(torch.tensor([0]))
