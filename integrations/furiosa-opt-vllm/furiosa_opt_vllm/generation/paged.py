"""Submit a call's rows to a paged decoder, whose cache vLLM's block tables address.

A call's rows take their tokens from one operand on the device, except that the last row of a
decoding run may take the token an uncollected call selects there; a request's rows run with the
adapter of its slot in the runner's list of adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder import RELEASED
from furiosa_opt_vllm.device import gather, upload

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from furiosa_opt_vllm.decoder import Decoder
    from furiosa_opt_vllm.device import Token
    from furiosa_opt_vllm.runner import Runner


@dataclass(frozen=True, slots=True)
class Call:
    """One call's rows in order: the request and the position of each, whether the call returns its
    output, and the device operand of their token IDs. A request's rows are consecutive positions,
    and the kept ones end them."""

    requests: Sequence[str]
    positions: Sequence[int]
    kept: Sequence[bool]
    tokens: engine.Tensor[engine.device.Dram]


def operand(
    decoder: Decoder, ids: list[int], fed: Mapping[int, Token]
) -> engine.Tensor[engine.device.Dram]:
    """A call's token IDs on the decoder's device: `ids`, except that each row in `fed` takes the
    token an uncollected call selects there. The host sends nothing when every row is fed."""
    if len(fed) == len(ids):
        return gather([fed[row] for row in range(len(ids))], decoder.device)
    known = upload(ids, decoder.vocabulary, decoder.device)
    if fed:
        _ = decoder.device.copy(
            [
                (output[index : index + 1].buffer, known[row : row + 1].buffer)
                for row, (output, index) in fed.items()
            ]
        )
    return known


def forward(
    runner: Runner, decoder: Decoder, call: Call, slots: Mapping[str, int]
) -> engine.Tensor[engine.device.Dram]:
    """`decoder`'s output of `call`'s rows, appended to the runner's cache in one flat engine
    batch, where each request runs with the adapter of its slot in `slots`, or none."""
    cache = runner.cache
    if cache is None:
        raise RuntimeError("initialize_kv_cache must precede paged execution")
    loaded = decoder.loaded
    if loaded is None:
        raise RuntimeError(RELEASED)
    # --8<-- [start:execute]
    adapters = runner.adapters.slots if runner.adapters is not None else ()
    sequences: list[engine.decoder.Sequence] = []
    for req_id, run in groupby(range(len(call.requests)), key=call.requests.__getitem__):
        rows = list(run)
        blocks = runner.requests[req_id].block_ids
        history = engine.decoder.History(
            call.positions[rows[0]], [engine.decoder.Slot.paged(group) for group in blocks]
        )
        keep = range(len(rows) - sum(call.kept[row] for row in rows), len(rows))
        slot = slots.get(req_id)
        adapter = adapters[slot] if slot is not None else None
        sequences.append(engine.decoder.Sequence(len(rows), history, keep, adapter=adapter))
    batch = engine.decoder.Batch(engine.decoder.Input.ids(call.tokens), sequences)
    return loaded.forward(decoder.device, cache, batch)
    # --8<-- [end:execute]
