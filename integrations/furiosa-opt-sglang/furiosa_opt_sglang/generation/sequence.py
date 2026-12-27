from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import torch

import furiosa_opt_engine as engine
from furiosa_opt_engine.batch import Batch, Call, Row, operand, prompt_prefix
from furiosa_opt_sglang.decoder import RELEASED, Decoder
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    from furiosa_opt_sglang.runner import Runner

    # Each call's hidden values, sequence scores or greedy tokens, with the (request, row) pairs.
    Rows = Iterator[tuple[list[tuple[int, int]], engine.HbmTensor]]


# PyTorch erases element types from integer tensor list conversion.
values = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


def forward(
    runner: Runner,
    batch: ScheduleBatch,
    snapshot: Batch,
    *,
    every: bool,
    feed: Mapping[int, engine.HbmTensor],
) -> Rows:
    """Each call's rows with their request rows: hidden values, sequence scores or a causal
    decoder's greedy token; a request in `feed` takes its row's token on the device."""
    model = runner.model.loaded
    pool = runner.req_to_token_pool
    if pool is None:
        raise RuntimeError("cache initialization must precede scheduled generation")
    yield from paged(model, model.core, pool, batch, snapshot, every=every, feed=feed)


def partition(
    lengths: Sequence[int], budget: int, slots: int | None
) -> Iterator[list[tuple[int, int]]]:
    """Each call's (request, row) pairs: at most `budget` rows, with multi-row requests in at most
    `slots` prompt slots."""
    queries = [(i, offset) for i, length in enumerate(lengths) for offset in range(length)]
    start = 0
    while start < len(queries):
        rows = queries[start : start + budget]
        end = prompt_prefix([i for i, _ in rows], slots)
        yield rows[:end]
        start += end


def paged(
    model: Model,
    decoder: Decoder,
    pool: ReqToTokenPool,
    batch: ScheduleBatch,
    snapshot: Batch,
    *,
    every: bool,
    feed: Mapping[int, engine.HbmTensor],
) -> Rows:
    """Model rows over the paged cache, as many calls as the decoder runs."""
    inputs = snapshot.tokens
    positions = snapshot.cached
    lengths = [len(tokens) for tokens in inputs]
    if model.cache is None:
        raise RuntimeError("cache initialization must precede paged generation")
    storage, weights = model.cache.storage, decoder.weights
    if storage is None or weights is None:
        raise RuntimeError(RELEASED)
    block = decoder.pool.block
    for rows in partition(lengths, decoder.rows, decoder.model.prompt_slots):
        query_positions = [positions[i] + offset for i, offset in rows]
        # Rows that take a selected token read none of the uploaded IDs.
        ids = [0 if i in feed else inputs[i][offset] for i, offset in rows]
        uploaded = (
            engine.HostTensor.from_dlpack(operand(ids, decoder.vocabulary)).to_hbm(decoder.device)
            if any(i not in feed for i, _ in rows)
            else None
        )
        # --8<-- [start:forward]
        call = Call[int].plan(
            [Row(i, positions[i] + offset, offset + 1 == lengths[i]) for i, offset in rows],
            every=every,
        )
        requests: list[engine.decoder.Request] = []
        for request in call.requests:
            i = request.sequence
            run = list(request.rows)
            blocks = (
                pool.req_to_token[
                    batch.reqs[i].kv.req_pool_idx, : query_positions[run[-1]] + 1 : block
                ]
                // block
            )
            last = engine.decoder.Keep.LAST if request.complete else engine.decoder.Keep.NONE
            tokens = feed.get(i)
            if tokens is None:
                assert uploaded is not None, "a row whose token is not on the device is uploaded"
                tokens = uploaded[run[0] : run[-1] + 1]
            requests.append(
                engine.decoder.Request(
                    [values(blocks)],
                    request.cached,
                    tokens,
                    engine.decoder.Keep.ALL if every else last,
                )
            )
        output = decoder.model.forward(weights, storage, requests)
        # --8<-- [end:forward]
        yield [rows[row] for row in call.kept], output
