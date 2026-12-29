"""Token IDs on the device: a call's input, and the rows of its output that select a token."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import numpy as np

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

Key = TypeVar("Key")


@dataclass(frozen=True, slots=True)
class Token:
    """A selected token: row `row` of a call's output on the device."""

    output: engine.Tensor[engine.device.Dram]
    row: int

    def operand(self) -> engine.Tensor[engine.device.Dram]:
        return self.output[self.row : self.row + 1]


def upload(
    ids: Sequence[int], vocabulary: int, device: engine.Device
) -> engine.Tensor[engine.device.Dram]:
    """`ids` on `device` as a call's I32 input; refuses one outside `vocabulary`, since the engine
    embeds an ID unread."""
    if any(not 0 <= token < vocabulary for token in ids):
        raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")
    return engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)


def gather(tokens: Sequence[Token], device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    """The selected `tokens` in order as a call's I32 input, without a copy through the host;
    consecutive rows of one output are a view of it."""
    first = tokens[0]
    if all(
        token.output is first.output and token.row == first.row + offset
        for offset, token in enumerate(tokens)
    ):
        return first.output[first.row : first.row + len(tokens)]
    joined = engine.Tensor.empty([len(tokens)], "int32", device=device)
    _ = device.copy([(token.operand(), joined[row : row + 1]) for row, token in enumerate(tokens)])
    return joined


def read(tokens: Mapping[Key, Sequence[Token]], device: engine.Device) -> dict[Key, list[int]]:
    """Each sequence's `tokens` on `device` read to the host, in order; each call output is copied
    once."""
    outputs = {id(token.output): token.output for rows in tokens.values() for token in rows}
    hosts = {key: output.to_host(device).numpy() for key, output in outputs.items()}
    return {
        key: [int(hosts[id(token.output)][token.row]) for token in rows]
        for key, rows in tokens.items()
    }
