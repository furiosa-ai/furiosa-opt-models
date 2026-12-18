from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, cast

import torch

import furiosa_opt_engine as engine
from furiosa_opt_sglang.batch import (
    ScheduledBatch,
    ScheduledInputRow,
    ScheduledSequence,
    SequenceInputRows,
    raise_framing,
)
from furiosa_opt_sglang.decoder import RELEASED, Decoder
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from collections.abc import Callable

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    from furiosa_opt_sglang.runner import Runner

    # Each call's hidden rows or greedy tokens, with the (request, row) pairs they hold.
    Rows = Iterator[tuple[list[tuple[int, int]], engine.decoder.Submission]]


# PyTorch erases element types from integer tensor list conversion.
values = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


def forward(
    runner: Runner,
    batch: ScheduleBatch,
    snapshot: ScheduledBatch | SequenceInputRows,
    *,
    keep_all_rows: bool,
    feed: Mapping[int, engine.HbmTensor | tuple[engine.HbmTensor | engine.decoder.Submission, int]],
) -> Rows:
    """Each call's rows with the request rows they hold: hidden rows, or a causal decoder's greedy
    token of each kept row; a request in `feed` takes its one row's token on the device."""
    model = runner.model.loaded
    pool = runner.req_to_token_pool
    if pool is None:
        raise RuntimeError("cache initialization must precede scheduled generation")
    # Retire completed outputs before allocating another full model output backing.
    runner.retain_many([])
    calls = list(
        paged(model, model.core, pool, batch, snapshot, keep_all_rows=keep_all_rows, feed=feed)
    )
    runner.retain_many([submission for _, submission in calls])
    unused = [submission for kept, submission in calls if not kept]
    if unused:
        # No sampling/readback will wait for empty prefill outputs; finish them before
        # the scheduler can accumulate more full-size logit output allocations.
        engine.decoder.wait_submissions(unused)
        runner.retain_many([])
    yield from calls


def paged(
    model: Model,
    decoder: Decoder,
    pool: ReqToTokenPool,
    batch: ScheduleBatch,
    snapshot: ScheduledBatch | SequenceInputRows,
    *,
    keep_all_rows: bool,
    feed: Mapping[int, engine.HbmTensor | tuple[engine.HbmTensor | engine.decoder.Submission, int]],
) -> Rows:
    """Submit one scheduler batch and yield its decoder-sized submissions over the paged cache."""
    positions = snapshot.cached
    lengths = snapshot.lengths
    if model.cache is None:
        raise RuntimeError("cache initialization must precede paged generation")
    storage, loaded, weights = model.cache.storage, decoder.model, decoder.weights
    if storage is None or weights is None:
        raise RuntimeError(RELEASED)
    block = decoder.pool.block

    def validate_framing() -> None:
        if snapshot.token_framing is not None:
            try:
                engine.decoder._validate_framing(*snapshot.token_framing)
            except ValueError as error:
                raise_framing(error)

    if any(position < 0 for position in positions):
        validate_framing()
        raise ValueError("cached token positions must be nonnegative")

    rows = [(i, offset) for i, length in enumerate(lengths) for offset in range(length)]
    # --8<-- [start:forward]
    token_sources: list[engine.HbmTensor | engine.decoder.Submission] = []
    source_indexes: dict[int, int] = {}
    for i, _ in rows:
        tokens = feed.get(i)
        if tokens is not None:
            source = tokens[0] if isinstance(tokens, tuple) else tokens
            key = id(source)
            if key not in source_indexes:
                source_indexes[key] = len(token_sources)
                token_sources.append(source)
    host_source = len(token_sources)
    host_rows = [row_index for row_index, (i, _) in enumerate(rows) if i not in feed]
    host_token_ids = snapshot.host_token_ids(host_rows) if host_rows else None
    sequences: list[ScheduledSequence] = []
    sequence_indexes: dict[int, int] = {}
    last_positions: dict[int, int] = {}
    for i, offset in rows:
        last_positions[i] = positions[i] + offset
    for i, last_position in last_positions.items():
        blocks = (
            pool.req_to_token[batch.reqs[i].kv.req_pool_idx, : last_position + 1 : block] // block
        )
        sequence_indexes[i] = len(sequences)
        sequences.append(ScheduledSequence([values(blocks)], None))

    scheduled_rows = []
    for row_index, (i, offset) in enumerate(rows):
        tokens = feed.get(i)
        if tokens is None:
            token_source, source_row = host_source, row_index
        elif isinstance(tokens, tuple):
            submission, source_row = tokens
            token_source = source_indexes[id(submission)]
        else:
            token_source, source_row = source_indexes[id(tokens)], offset
        scheduled_rows.append(
            ScheduledInputRow(
                sequence_indexes[i],
                positions[i] + offset,
                offset + 1 == lengths[i],
                token_source,
                source_row,
            )
        )
    try:
        outputs = loaded.forward_scheduled_batch(
            weights,
            token_sources=token_sources,
            scheduled_rows=scheduled_rows,
            sequence_inputs=sequences,
            keep_all_rows=keep_all_rows,
            cache=storage,
            host_token_ids=host_token_ids,
            vocabulary_size=decoder.vocabulary,
            token_framing=snapshot.token_framing,
        )
    except ValueError as error:
        raise_framing(error)
    # --8<-- [end:forward]
    for output in outputs:
        yield [rows[row] for row in output.kept_rows], output.submission
