"""A decoder's calls on host memory, so that a test without a chip runs what a step submits."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import furiosa_opt_models as engine

BLOCK = 16


class Rows:
    """Rows of token IDs on a device: slices share them, as an engine tensor's do."""

    def __init__(self, values: Any) -> None:
        self.values: NDArray[Any] = np.asarray(values)

    def __getitem__(self, rows: slice) -> Rows:
        return Rows(self.values[rows])

    def to_host(self, _device: object = None) -> Rows:
        return self

    def to_device(self, _device: object) -> Rows:
        return self

    def numpy(self) -> NDArray[Any]:
        return self.values


class Model:
    """A causal model that selects each kept row's token from every token its sequence caches up to
    it, and keeps the token IDs each of its `calls` reads."""

    # A launch of the engine holds fewer rows than the calls of the tests append.
    spec = SimpleNamespace(window=4 * BLOCK, rows=4, prompt_slots=1)

    def __init__(self) -> None:
        self.calls: list[list[int]] = []

    def metadata(self, sequences: Sequence[engine.decoder.Sequence], _caches: object) -> Any:
        return SimpleNamespace(to_device=lambda _device: sequences)

    def forward(
        self,
        _device: object,
        tokens: Rows,
        sequences: Sequence[engine.decoder.Sequence],
        caches: list[dict[int, int]],
    ) -> Rows:
        self.calls.append(tokens.values.tolist())
        appended, selected = iter(self.calls[-1]), []
        for sequence in sequences:
            [table], [cache] = sequence.cache, caches
            assert isinstance(table, engine.decoder.cache.Table.Paged)
            match sequence.keep:
                case engine.decoder.Keep.All():
                    kept = range(sequence.len)
                case engine.decoder.Keep.Last():
                    kept = range(sequence.len - 1, sequence.len)
                case engine.decoder.Keep.Range(start=start, stop=stop):
                    kept = range(start, stop)
                case keep:
                    raise AssertionError(f"a step keeps {keep} of no request")
            for row in range(sequence.len):
                last = sequence.past + row
                slots = [table.blocks[p // BLOCK] * BLOCK + p % BLOCK for p in range(last + 1)]
                cache[slots[-1]] = next(appended)
                if row in kept:
                    selected.append(self.select([cache[slot] for slot in slots]))
        assert next(appended, None) is None, "a call reads one token a row"
        return Rows(np.asarray(selected, dtype=np.int32))

    @staticmethod
    def select(tokens: Sequence[int]) -> int:
        """The token after `tokens`, below 90, which any other prefix is unlikely to select."""
        return sum((place + 1) * token for place, token in enumerate(tokens)) % 90


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The device whose caches, tensors and copies lie in host memory, on which `Model` runs."""

    def copy(pairs: Sequence[tuple[Rows, Rows]]) -> None:
        for source, target in pairs:
            target.values[:] = source.values

    def empty(shape: list[int], dtype: str, *, device: object) -> Rows:
        return Rows(np.empty(shape, dtype))

    tensor = SimpleNamespace(from_dlpack=Rows, empty=empty)
    monkeypatch.setattr(engine, "Tensor", tensor)
    monkeypatch.setattr(engine.decoder, "Input", SimpleNamespace(ids=lambda tokens: tokens))
    monkeypatch.setattr(engine.decoder, "Cache", lambda _spec, _device, _blocks: {})
    return SimpleNamespace(copy=copy)
