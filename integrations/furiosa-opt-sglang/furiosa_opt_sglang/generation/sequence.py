from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, cast

import torch

import furiosa_opt_models as engine
from furiosa_opt_models.batch import Batch, Call, Row, operand
from furiosa_opt_sglang.decoder import RELEASED, Decoder
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    from furiosa_opt_sglang.runner import Runner

    # Each call's hidden values, sequence scores or greedy tokens, with the (request, row) pairs.
    Rows = Iterator[tuple[list[tuple[int, int]], engine.Tensor[engine.Hbm]]]


# PyTorch erases element types from integer tensor list conversion.
values = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


def forward(
    runner: Runner,
    batch: ScheduleBatch,
    snapshot: Batch,
    *,
    every: bool,
    feed: Mapping[int, engine.Tensor[engine.Hbm]],
) -> Rows:
    """Each call's rows with their request rows: hidden values, sequence scores or a causal
    decoder's greedy token; a request in `feed` takes its row's token on the device."""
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
    snapshot: Batch,
    *,
    every: bool,
    feed: Mapping[int, engine.Tensor[engine.Hbm]],
) -> Rows:
    """Model rows over the paged cache, as many calls as the decoder runs."""
    inputs = snapshot.tokens
    positions = snapshot.cached
    lengths = [len(tokens) for tokens in inputs]
    if model.cache is None:
        raise RuntimeError("cache initialization must precede paged generation")
    storage, loaded = model.cache.storage, decoder.loaded
    if storage is None or loaded is None:
        raise RuntimeError(RELEASED)
    block = decoder.pool.block
    queries = [(i, offset) for i, length in enumerate(lengths) for offset in range(length)]
    for start in range(0, len(queries), decoder.rows):
        rows = queries[start : start + decoder.rows]
        query_positions = [positions[i] + offset for i, offset in rows]
        # Rows that take a selected token read none of the uploaded IDs.
        ids = [0 if i in feed else inputs[i][offset] for i, offset in rows]
        uploaded = (
            engine.Tensor.from_dlpack(operand(ids, decoder.vocabulary)).to_hbm(decoder.device)
            if any(i not in feed for i, _ in rows)
            else None
        )
        # --8<-- [start:forward]
        call = Call[int].plan(
            [Row(i, positions[i] + offset, offset + 1 == lengths[i]) for i, offset in rows],
            every=every,
        )
        sequences: list[engine.decoder.Sequence] = []
        overrides: list[engine.decoder.Override] = []
        for request in call.requests:
            i = request.sequence
            run = request.rows
            blocks = (
                pool.req_to_token[
                    batch.reqs[i].kv.req_pool_idx, : query_positions[run[-1]] + 1 : block
                ]
                // block
            )
            last = engine.decoder.Keep.LAST if request.complete else engine.decoder.Keep.NONE
            history = engine.decoder.History(
                request.cached, [engine.decoder.Slot.paged(values(blocks))]
            )
            sequences.append(
                engine.decoder.Sequence(
                    len(run), history, engine.decoder.Keep.ALL if every else last
                )
            )
            if (tokens := feed.get(i)) is not None:
                overrides.append(engine.decoder.Override(run[0], tokens))
        if uploaded is None:
            if len(rows) == 1 and len(overrides) == 1:
                batch_input = engine.decoder.Input.ids(overrides[0].rows)
            else:
                base = engine.Tensor.from_buffer(
                    engine.HbmBuffer(decoder.device, len(rows) * 4), [len(rows)], "int32"
                )
                batch_input = engine.decoder.Input.mixed(base, overrides)
        elif overrides:
            batch_input = engine.decoder.Input.mixed(uploaded, overrides)
        else:
            batch_input = engine.decoder.Input.ids(uploaded)
        output = loaded.forward(storage, engine.decoder.Batch(batch_input, sequences))
        # --8<-- [end:forward]
        yield [rows[row] for row in call.kept], output
