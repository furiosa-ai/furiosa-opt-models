"""Submit a scheduled batch to a paged decoder, whose cache vLLM's block tables address.

Scheduled rows take host IDs uploaded inside the Rust batch call, or a token from an uncollected
submission; a sequence's rows run with the adapter of its slot in the runner's list of adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias

from furiosa_opt_engine.decoder import wait_submissions
from furiosa_opt_vllm.batch import ScheduledInputRow, ScheduledSequence

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.batch import Row
    from furiosa_opt_vllm.runner import Runner

    Entry: TypeAlias = Callable[
        ...,
        list[engine.decoder.ScheduledBatchResult],
    ]


@dataclass(frozen=True, slots=True)
class Feed:
    """What a call's rows take: the host token IDs for rows the host knows, and each other
    row's token, in an uncollected call's output at its row there; `keep_all_rows` keeps every row
    before such a token. A sequence runs with the adapter of its slot in `slots`, or none."""

    host_token_ids: list[int] | None
    fed: Mapping[int, tuple[engine.decoder.Submission, int]]
    keep_all_rows: bool
    slots: Mapping[str, int]
    vocabulary_size: int


def forward(
    runner: Runner, entry: Entry, rows: Sequence[Row[str]], feed: Feed
) -> list[engine.decoder.ScheduledBatchResult]:
    """Plan and submit scheduled rows with one Rust call, keeping each sequence's adapter slot."""
    cache = runner.cache
    if cache is None:
        raise RuntimeError("initialize_kv_cache must precede paged execution")
    # --8<-- [start:execute]
    token_sources: list[engine.HbmTensor | engine.decoder.Submission] = []
    source_indexes: dict[int, int] = {}
    for row_index in range(len(rows)):
        if (fed := feed.fed.get(row_index)) is None:
            continue
        selector, _ = fed
        key = id(selector)
        if key not in source_indexes:
            source_indexes[key] = len(token_sources)
            token_sources.append(selector)
    host_source = len(token_sources)
    sequence_indexes: dict[str, int] = {}
    sequences: list[ScheduledSequence] = []
    scheduled_rows = []
    for row_index, row in enumerate(rows):
        if row.sequence not in sequence_indexes:
            sequence_indexes[row.sequence] = len(sequences)
            request = runner.requests[row.sequence]
            sequences.append(ScheduledSequence(request.block_ids, feed.slots.get(row.sequence)))
        if (fed := feed.fed.get(row_index)) is not None:
            selector, token_row = fed
            source, source_row = source_indexes[id(selector)], token_row
        else:
            if feed.host_token_ids is None:
                raise RuntimeError("rows with known tokens need the uploaded IDs")
            source, source_row = host_source, row_index
        scheduled_rows.append(
            ScheduledInputRow(
                sequence_indexes[row.sequence],
                row.position,
                row.last_in_sequence_chunk,
                source,
                source_row,
            )
        )
    adapters = runner.adapters.slots if runner.adapters is not None else None
    # Free completed output owners before this call allocates its next output backing.
    runner.retain_many([])
    outputs = entry(
        token_sources=token_sources,
        scheduled_rows=scheduled_rows,
        sequence_inputs=sequences,
        keep_all_rows=feed.keep_all_rows,
        cache=cache,
        host_token_ids=feed.host_token_ids,
        vocabulary_size=feed.vocabulary_size,
        adapters=adapters,
    )
    runner.retain_many([output.submission for output in outputs])
    unused = [output.submission for output in outputs if not output.kept_rows]
    if unused:
        # Non-final prefill has no sampling/readback dependency to wait for its work.
        # Finish these chunks now so their full-size output allocations cannot accumulate
        # across scheduler steps; sampled/scored outputs retain their asynchronous contract.
        wait_submissions(unused)
        runner.retain_many([])
    return outputs
    # --8<-- [end:execute]
