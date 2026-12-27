from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING, cast

import torch

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder import RELEASED, Decoder, gather, upload
from furiosa_opt_sglang.generation.inputs import Inputs
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    from furiosa_opt_sglang.runner import Runner

    # Each call's hidden values, sequence scores or greedy tokens, with the (request, row) pairs.
    Rows = Iterator[tuple[list[tuple[int, int]], engine.Tensor[engine.device.Dram]]]


# PyTorch erases element types from integer tensor list conversion.
values = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


def forward(
    runner: Runner,
    batch: ScheduleBatch,
    snapshot: Inputs,
    *,
    every: bool,
    feed: Mapping[int, engine.Tensor[engine.device.Dram]],
) -> Rows:
    """Each call's rows with their request rows: hidden values, sequence scores or a causal
    decoder's greedy token; a request in `feed` takes its one row's token on the device."""
    model = runner.model.loaded
    pool = runner.req_to_token_pool
    if pool is None:
        raise RuntimeError("cache initialization must precede scheduled generation")
    yield from paged(model, model.core, pool, batch, snapshot, every=every, feed=feed)


def paged(
    model: Model,
    decoder: Decoder,
    pool: ReqToTokenPool,
    batch: ScheduleBatch,
    snapshot: Inputs,
    *,
    every: bool,
    feed: Mapping[int, engine.Tensor[engine.device.Dram]],
) -> Rows:
    """Model rows over the paged cache, as many calls as the decoder runs."""
    inputs = snapshot.tokens
    if model.cache is None:
        raise RuntimeError("cache initialization must precede paged generation")
    storage, loaded = model.cache.storage, decoder.loaded
    if storage is None or loaded is None:
        raise RuntimeError(RELEASED)
    block, device = decoder.pool.block, decoder.device
    queries = [(i, offset) for i, tokens in enumerate(inputs) for offset in range(len(tokens))]
    for start in range(0, len(queries), decoder.rows):
        rows = queries[start : start + decoder.rows]
        # --8<-- [start:forward]
        sequences: list[engine.decoder.Sequence] = []
        kept: list[tuple[int, int]] = []
        fed: list[tuple[int, engine.Tensor[engine.device.Dram]]] = []
        row = 0
        for i, run in groupby(rows, key=itemgetter(0)):
            offsets = [offset for _, offset in run]
            cached = snapshot.cached[i] + offsets[0]
            end = cached + len(offsets)
            blocks = pool.req_to_token[batch.reqs[i].kv.req_pool_idx, :end:block] // block
            complete = offsets[-1] + 1 == len(inputs[i])
            if every:
                keep = engine.decoder.Keep.ALL
                kept.extend((i, offset) for offset in offsets)
            elif complete:
                keep = engine.decoder.Keep.LAST
                kept.append((i, offsets[-1]))
            else:
                keep = engine.decoder.Keep.NONE
            if (token := feed.get(i)) is not None:
                fed.append((row, token))
            history = engine.decoder.History(cached, [engine.decoder.Slot.paged(values(blocks))])
            sequences.append(engine.decoder.Sequence(len(offsets), history, keep))
            row += len(offsets)
        if len(fed) == len(rows):
            tokens = gather([token for _, token in fed], device)
        else:
            # Rows that take a selected token read none of the uploaded IDs.
            ids = [0 if i in feed else inputs[i][offset] for i, offset in rows]
            tokens = upload(ids, decoder.vocabulary, device)
            if fed:
                _ = device.copy(
                    [(token.buffer, tokens[row : row + 1].buffer) for row, token in fed]
                )
        call = engine.decoder.Batch(engine.decoder.Input.ids(tokens), sequences)
        output = loaded.forward(device, storage, call)
        # --8<-- [end:forward]
        yield kept, output
