"""Draft each request's next tokens with a causal language model loaded beside the target.

- `Drafter.load` loads beside a decoder target, with the same vocabulary and block size,
  and a context window that holds the target's context.
- `Drafting` is a drafter with its cache, which the target's block tables address, and the
  leading positions of each request that cache holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, final

from vllm.platforms import current_platform

import furiosa_opt_engine as engine
from furiosa_opt_engine._submission import SubmissionTracker
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.admission import Refused
from furiosa_opt_vllm.batch import Row, ScheduledInputRow, ScheduledSequence
from furiosa_opt_vllm.decoder import PES, RELEASED, Decoder
from furiosa_opt_vllm.device import read

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    from furiosa_opt_vllm.admission import Draft


@dataclass(frozen=True, slots=True)
class Drafter:
    """A loaded draft model whose cache takes the target's token IDs and block tables."""

    model: engine.Decoder
    device: engine.Device
    vocabulary: int
    pool: engine.decoder.Pool
    layers: range

    @classmethod
    def load(cls, draft: Draft, target: Decoder | None) -> Drafter:
        """`draft`'s model on its placement, by default on the chips the target left free, for a
        target whose decoder is `target`."""
        if target is None:
            raise Refused(
                "speculative_config.model",
                "speculative_config.model requires a target whose attention cache takes token IDs",
            )
        if draft.model.get_vocab_size() != target.vocabulary:
            raise Refused(
                "speculative_config.model",
                "requires the target vocabulary and cache block size",
            )
        if target.model is None:
            raise RuntimeError(RELEASED)
        match target.model.cache.groups:
            case [engine.decoder.Group(kind=engine.decoder.Kind.Paged(), window=None) as group]:
                target_pool = target.model.cache.pools[group.pool]
            case _:
                raise Refused(
                    "speculative_config.model", "requires one full-history target attention group"
                )
        if draft.parallel.pipeline_parallel_size != 1:
            raise Refused(
                "speculative_config.pipeline_parallel_size", "requires pipeline_parallel_size=1"
            )
        options = engine.LoadOptions().chips(draft.parallel.tensor_parallel_size)
        if draft.cache_dtype is not None:
            options = options.kv_cache(draft.cache_dtype)
        located = checkpoint.located(draft.model, draft.download_dir)
        options.parse(located.mapped())
        placement = (
            engine.Placement(draft.placement.chips, range(*draft.placement.pes))
            if draft.placement is not None
            else engine.Placement(
                [
                    current_platform.device_id_to_physical_device_id(rank)
                    for rank in range(
                        target.model.chips,
                        target.model.chips + draft.parallel.tensor_parallel_size,
                    )
                ],
                PES,
            )
        )
        device = engine.Device(placement)
        loaded = options.load(located.mapped(), device)
        match loaded:
            case engine.Decoder(output=engine.decoder.Output.TOKENS):
                model = loaded
            case _:
                raise Refused(
                    "speculative_config.model",
                    "speculative_config.model requires a token-input CausalLM attention cache",
                )
        match model.cache.groups:
            case [engine.decoder.Group(kind=engine.decoder.Kind.Paged(), window=None) as group]:
                pool = model.cache.pools[group.pool]
            case _:
                raise Refused(
                    "speculative_config.model", "requires one full-history attention cache group"
                )
        if pool.block != target_pool.block:
            raise Refused(
                "speculative_config.model",
                "speculative_config.model requires the target vocabulary and cache block size",
            )
        if model.window < draft.max_model_len:
            raise Refused(
                "speculative_config.model",
                "speculative_config.model requires a context window at least max_model_len",
            )
        return cls(model, device, target.vocabulary, pool, group.layers)

    def capacity(self) -> int:
        """Cache blocks that fit in the free memory of the draft model's device."""
        return min(
            max(0, self.device.available - Decoder.workspace)
            // (self.pool.bytes * len(self.layers)),
            2**31 // self.pool.bytes,
        )


@dataclass(frozen=True, slots=True)
class Plan:
    """What one request appends and drafts in a proposal: the known positions `start:end` its
    cache lacks, then `drafts` tokens."""

    req_id: str
    blocks: list[int]
    start: int
    end: int
    drafts: int


@final
class Drafting(SubmissionTracker[engine.decoder.Submission]):
    """A drafter with a cache of `blocks` blocks, addressed by the block tables of the runner's
    `requests`."""

    def __init__(
        self, drafter: Drafter, blocks: int, requests: Mapping[str, CachedRequestState]
    ) -> None:
        self.drafter = drafter
        self.cache = engine.decoder.Cache(drafter.model.cache, blocks)
        self.requests = requests
        self.init_submissions(engine.decoder)
        # req_id -> how many of the request's leading positions the cache holds.
        self.cached: dict[str, int] = {}

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> list[list[int]]:
        """Up to `count` greedy drafts after each request's known tokens in `batch`, in batch order;
        none for a request that sampled no token this step."""
        model = self.drafter.model
        plans: dict[int, Plan] = {}
        for index, tokens in enumerate(sampled):
            if not tokens or not count:
                continue
            req_id = batch.req_ids[index]
            blocks = self.requests[req_id].block_ids[0]
            end = int(batch.num_tokens_no_spec[index])
            # vLLM's blocks hold the known tokens and a slot per draft, but end at max_model_len.
            room = min(len(blocks) * self.drafter.pool.block, model.window)
            assert end <= room, "the target's blocks hold every known token"
            # The final known token may replace a rejected draft, so it is always appended again.
            start = min(self.cached.get(req_id, 0), end - 1)
            plans[index] = Plan(req_id, blocks, start, end, min(count, room - end + 1))
        drafts = self.append(batch, plans)
        # Draft each later position from the previous draft in one scheduler batch.
        for step in range(1, max((plan.drafts for plan in plans.values()), default=0)):
            live = [index for index, plan in plans.items() if plan.drafts > step]
            token_sources: list[engine.HbmTensor | engine.decoder.Submission] = []
            source_indexes: dict[int, int] = {}
            sequences: list[ScheduledSequence] = []
            scheduled_rows = []
            for index in live:
                last, row = drafts[index][-1]
                key = id(last)
                if key not in source_indexes:
                    source_indexes[key] = len(token_sources)
                    token_sources.append(last)
                sequences.append(ScheduledSequence([plans[index].blocks], None))
                scheduled_rows.append(
                    ScheduledInputRow(
                        len(sequences) - 1,
                        plans[index].end + step - 1,
                        True,
                        source_indexes[key],
                        row,
                    )
                )
            outputs = model.forward_scheduled_batch(
                token_sources=token_sources,
                scheduled_rows=scheduled_rows,
                sequence_inputs=sequences,
                keep_all_rows=False,
                cache=self.cache,
            )
            self.retain_many([submission for submission, _, _ in outputs])
            for output in outputs:
                for output_row, input_row in enumerate(output.kept_rows):
                    drafts[live[input_row]].append((output.submission, output_row))
        # Read the drafts once every call is submitted, then record what the cache now holds.
        proposed = read(drafts)
        for plan in plans.values():
            self.cached[plan.req_id] = plan.end + plan.drafts - 1
        return [proposed.get(index, []) for index in range(len(sampled))]

    def retire(self, req_id: str) -> None:
        """Forget what the cache holds of `req_id`, whose blocks vLLM freed or replaced."""
        _ = self.cached.pop(req_id, None)

    def append(
        self, batch: InputBatch, plans: Mapping[int, Plan]
    ) -> dict[int, list[tuple[engine.decoder.Submission, int]]]:
        """Append every planned request's missing known positions in one batch call; each first
        draft is the output row written at that request's last known position."""
        model = self.drafter.model
        rows = [
            Row(index, position, position + 1 == plan.end)
            for index, plan in plans.items()
            for position in range(plan.start, plan.end)
        ]
        drafts: dict[int, list[tuple[engine.decoder.Submission, int]]] = {
            index: [] for index in plans
        }
        if not rows:
            return drafts
        ids = [int(batch.token_ids_cpu[row.sequence, row.position]) for row in rows]
        sequence_indexes: dict[int, int] = {}
        sequences: list[ScheduledSequence] = []
        scheduled_rows = []
        for row_index, row in enumerate(rows):
            if row.sequence not in sequence_indexes:
                sequence_indexes[row.sequence] = len(sequences)
                sequences.append(ScheduledSequence([plans[row.sequence].blocks], None))
            scheduled_rows.append(
                ScheduledInputRow(
                    sequence_indexes[row.sequence],
                    row.position,
                    row.last_in_sequence_chunk,
                    0,
                    row_index,
                )
            )
        outputs = model.forward_scheduled_batch(
            token_sources=[],
            scheduled_rows=scheduled_rows,
            sequence_inputs=sequences,
            keep_all_rows=False,
            cache=self.cache,
            host_token_ids=ids,
            vocabulary_size=self.drafter.vocabulary,
        )
        self.retain_many([submission for submission, _, _ in outputs])
        for output in outputs:
            for output_row, input_row in enumerate(output.kept_rows):
                drafts[rows[input_row].sequence].append((output.submission, output_row))
        return drafts
