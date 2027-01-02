"""Stand-ins for the engine's device: a decoder's calls run on host arrays, so that a test without a
chip reads what each call was given and what it selects."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import final

import numpy as np
import pytest
from numpy.typing import NDArray

import furiosa_opt_models as engine


@final
@dataclass(eq=False)
class Array:
    """An engine tensor whose memory is a host array; a slice of it is a view."""

    values: NDArray[np.int32]

    @classmethod
    def from_dlpack(cls, values: NDArray[np.int32]) -> Array:
        return cls(values)

    @classmethod
    def empty(cls, shape: list[int], dtype: str, *, device: Device) -> Array:
        return cls(np.zeros(shape, dtype=dtype))

    def __getitem__(self, rows: slice) -> Array:
        return Array(self.values[rows])

    def to_device(self, device: Device) -> Array:
        return Array(self.values.copy())

    def to_host(self, device: Device) -> Array:
        return Array(self.values.copy())

    def numpy(self) -> NDArray[np.int32]:
        return self.values


@final
class Device:
    """The memory `Array`s lie in."""

    def copy(self, pairs: Sequence[tuple[Array, Array]]) -> None:
        for source, target in pairs:
            target.values[:] = source.values


@final
@dataclass
class Successor:
    """A causal model that selects the token after each row's own, and keeps its `calls`: the
    sequences of each, and its token operand."""

    spec: engine.decoder.Spec
    calls: list[tuple[list[engine.decoder.Sequence], list[int]]] = field(default_factory=list)

    @dataclass
    class Metadata:
        sequences: list[engine.decoder.Sequence]

        def to_device(self, device: Device) -> Successor.Metadata:
            return self

    def metadata(
        self, sequences: Sequence[engine.decoder.Sequence], caches: Sequence[object]
    ) -> Metadata:
        return self.Metadata(list(sequences))

    def forward(
        self, device: Device, tokens: Array, metadata: Metadata, caches: Sequence[object]
    ) -> Array:
        self.calls.append((metadata.sequences, tokens.values.tolist()))
        rows, start = [], 0
        for sequence in metadata.sequences:
            assert isinstance(sequence.keep, engine.decoder.Keep.Range)
            rows += range(start + sequence.keep.start, start + sequence.keep.stop)
            start += sequence.len
        assert start == len(tokens.values), "the operand holds one token a row"
        return Array(tokens.values[rows] + 1)


@pytest.fixture
def host_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine's tensors, token inputs and caches on the host."""
    monkeypatch.setattr(engine, "Tensor", Array)
    monkeypatch.setattr(engine.decoder, "Input", SimpleNamespace(ids=lambda tokens: tokens))
    monkeypatch.setattr(engine.decoder, "Cache", lambda spec, device, blocks: spec)
