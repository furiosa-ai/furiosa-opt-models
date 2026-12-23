"""Submit a planned call to a paged decoder, whose cache vLLM's block tables address.

A call's rows take their tokens from one operand on the device, except that the last row of a
decoding run may take the token an uncollected call selects there; a sequence's rows run with the
adapter of its slot in the runner's list of adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import furiosa_opt_engine as engine
from furiosa_opt_engine.batch import operand
from furiosa_opt_vllm.decoder import RELEASED

if TYPE_CHECKING:
    from collections.abc import Mapping

    from furiosa_opt_engine.batch import Call
    from furiosa_opt_vllm.decoder import Decoder
    from furiosa_opt_vllm.runner import Runner


@dataclass(frozen=True, slots=True)
class Feed:
    """What a call's rows take: the device `operand` of the rows the host knows, and each other
    row's token, in an uncollected call's output at its row there; `every` keeps the rows before
    such a token. A sequence's rows run with the adapter of its slot in `slots`, or none."""

    operand: engine.Tensor[engine.Hbm] | None
    fed: Mapping[int, tuple[engine.Tensor[engine.Hbm], int]]
    every: bool
    slots: Mapping[str, int]


def upload(
    decoder: Decoder, ids: list[int], fed: Mapping[int, tuple[engine.Tensor[engine.Hbm], int]]
) -> engine.Tensor[engine.Hbm] | None:
    """A call's token IDs on the decoder's device in one copy, none when every row takes a `fed`
    token instead."""
    if len(fed) >= len(ids):
        return None
    return engine.Tensor.from_dlpack(operand(ids, decoder.vocabulary)).to_hbm(decoder.device)


def forward(
    runner: Runner, decoder: Decoder, call: Call[str], feed: Feed
) -> engine.Tensor[engine.Hbm]:
    """`decoder`'s output of `call`'s rows, appended to the runner's cache in one flat engine
    batch with device-side token overrides for uncollected decoding runs and per-sequence
    adapters."""
    cache = runner.cache
    if cache is None:
        raise RuntimeError("initialize_kv_cache must precede paged execution")
    loaded = decoder.loaded
    if loaded is None:
        raise RuntimeError(RELEASED)
    # --8<-- [start:execute]
    kept = set(call.kept)
    adapters = runner.adapters.slots if runner.adapters is not None else ()
    total = sum(len(request.rows) for request in call.requests)
    sequences: list[engine.decoder.Sequence] = []
    overrides: list[engine.decoder.Override] = []
    for request in call.requests:
        run = request.rows
        blocks = runner.requests[request.sequence].block_ids
        history = engine.decoder.History(
            request.cached, [engine.decoder.Slot.paged(group) for group in blocks]
        )
        slot = feed.slots.get(request.sequence)
        adapter = adapters[slot] if slot is not None else None
        last = engine.decoder.Keep.LAST if request.complete else engine.decoder.Keep.NONE
        # Kept rows end a run, so a run kept from its first row returns every row.
        keep = engine.decoder.Keep.ALL if run[0] in kept else last
        sequences.append(engine.decoder.Sequence(len(run), history, keep, adapter=adapter))
        for row in run:
            if (fed := feed.fed.get(row)) is not None:
                selector, index = fed
                overrides.append(engine.decoder.Override(row, selector[index : index + 1]))
    if feed.operand is None:
        if len(overrides) < total:
            raise RuntimeError("rows with known tokens need the uploaded IDs")
        if total == 1 and len(overrides) == 1:
            batch_input = engine.decoder.Input.ids(overrides[0].rows)
        else:
            base = engine.Tensor.from_buffer(
                engine.HbmBuffer(decoder.device, total * 4), [total], "int32"
            )
            batch_input = engine.decoder.Input.mixed(base, overrides)
    elif overrides:
        batch_input = engine.decoder.Input.mixed(feed.operand, overrides)
    else:
        batch_input = engine.decoder.Input.ids(feed.operand)
    return loaded.forward(cache, engine.decoder.Batch(batch_input, sequences))
    # --8<-- [end:execute]
