"""Token IDs on the device: those the host knows, and those engine calls select there, each the
output of its call and its row in it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias, TypeVar

import numpy as np

import furiosa_opt_models as engine

if TYPE_CHECKING:
    # The output of the call that selects a token, and the token's row there.
    Token: TypeAlias = tuple[engine.Tensor[engine.device.Dram], int]

Identity = TypeVar("Identity")


def upload(
    ids: Sequence[int], vocabulary: int, device: engine.Device
) -> engine.Tensor[engine.device.Dram]:
    """`ids` on `device` as a call's I32 input; refuses one outside `vocabulary`, since the engine
    embeds an ID unread."""
    if any(not 0 <= id < vocabulary for id in ids):
        raise ValueError(f"token IDs must lie in the vocabulary of {vocabulary} tokens")
    return engine.Tensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_device(device)


def gather(tokens: Sequence[Token], device: engine.Device) -> engine.Tensor[engine.device.Dram]:
    """The selected `tokens` in order as a call's I32 input, without a copy through the host;
    consecutive rows of one output are a view of it."""
    output, first = tokens[0]
    if all(other is output and row == first + offset for offset, (other, row) in enumerate(tokens)):
        return output[first : first + len(tokens)]
    joined = engine.Tensor.from_buffer(
        engine.DramBuffer(device, len(tokens) * 4), [len(tokens)], "int32"
    )
    _ = device.copy(
        [
            (other[row : row + 1].buffer, joined[offset : offset + 1].buffer)
            for offset, (other, row) in enumerate(tokens)
        ]
    )
    return joined


def read(
    tokens: Mapping[Identity, Sequence[Token]], device: engine.Device
) -> dict[Identity, list[int]]:
    """Each sequence's `tokens` on `device` read to the host, in order; each call output is copied
    once."""
    outputs = {id(output): output for rows in tokens.values() for output, _ in rows}
    hosts = {key: output.to_host(device).numpy() for key, output in outputs.items()}
    return {
        sequence: [int(hosts[id(output)][row]) for output, row in rows]
        for sequence, rows in tokens.items()
    }
