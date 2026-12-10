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
from furiosa_opt_vllm import checkpoint
from furiosa_opt_vllm.admission import Refused
from furiosa_opt_vllm.batch import Call, Row, operand
from furiosa_opt_vllm.decoder import PES, RELEASED, Decoder
from furiosa_opt_vllm.device import read

if TYPE_CHECKING:
    from collections.abc import Mapping

    from furiosa_opt_vllm.admission import Draft
    from furiosa_opt_vllm.states import CachedRequestState, InputBatch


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
    slot: int
    blocks: list[int]
    start: int
    end: int
    drafts: int


@final
class Drafting:
    """A drafter with a cache of `blocks` blocks, addressed by the block tables of the runner's
    `requests`."""

    def __init__(
        self, drafter: Drafter, blocks: int, requests: Mapping[str, CachedRequestState]
    ) -> None:
        self.drafter = drafter
        self.cache = engine.decoder.Cache(drafter.model.cache, blocks)
        self.requests = requests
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
            slot = batch.req_id_to_index[req_id]
            blocks = self.requests[req_id].block_ids[0]
            end = int(batch.num_tokens_no_spec[slot])
            # vLLM's blocks hold the known tokens and a slot per draft, but end at max_model_len.
            room = min(len(blocks) * self.drafter.pool.block, model.window)
            assert end <= room, "the target's blocks hold every known token"
            # The final known token may replace a rejected draft, so it is always appended again.
            start = min(self.cached.get(req_id, 0), end - 1)
            plans[index] = Plan(req_id, slot, blocks, start, end, min(count, room - end + 1))
        drafts = self.append(batch, plans)
        # Draft each later position from the previous draft, in calls of at most `rows` requests.
        for step in range(1, max((plan.drafts for plan in plans.values()), default=0)):
            live = [index for index, plan in plans.items() if plan.drafts > step]
            for first in range(0, len(live), model.rows):
                part = live[first : first + model.rows]
                output = model.forward(
                    [
                        engine.decoder.Request(
                            [plans[index].blocks], plans[index].end + step - 1, last[row : row + 1]
                        )
                        for index in part
                        for last, row in [drafts[index][-1]]
                    ],
                    self.cache,
                )
                for row, index in enumerate(part):
                    drafts[index].append((output, row))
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
    ) -> dict[int, list[tuple[engine.HbmTensor, int]]]:
        """Append the known positions each planned request's cache lacks, in calls of at most
        `rows` rows; each request's first draft is on the device, in the output of the call that
        appends its last known position, at its row there."""
        model = self.drafter.model
        rows = [
            Row(index, position, position + 1 == plan.end)
            for index, plan in plans.items()
            for position in range(plan.start, plan.end)
        ]
        drafts: dict[int, list[tuple[engine.HbmTensor, int]]] = {index: [] for index in plans}
        for first in range(0, len(rows), model.rows):
            chunk = rows[first : first + model.rows]
            call = Call[int].plan(chunk, every=False)
            ids = engine.HostTensor.from_dlpack(
                operand(
                    [
                        int(batch.token_ids_cpu[plans[row.sequence].slot, row.position])
                        for row in chunk
                    ],
                    self.drafter.vocabulary,
                )
            ).to_hbm(self.drafter.device)
            requests = [
                engine.decoder.Request(
                    [plans[run.sequence].blocks],
                    run.cached,
                    ids[run.rows[0] : run.rows[-1] + 1],
                    engine.decoder.Keep.LAST if run.complete else engine.decoder.Keep.NONE,
                )
                for run in call.requests
            ]
            output = model.forward(requests, self.cache)
            for row, run in enumerate(run for run in call.requests if run.complete):
                drafts[run.sequence].append((output, row))
        return drafts
