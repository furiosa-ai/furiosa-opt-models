"""vLLM's scheduler over a cache that keeps each request's blocks on one of the decoder's chips."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    ManagerConfig,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from furiosa_opt_vllm.config import Burst
from furiosa_opt_vllm.decoder import scheduler as decoder_scheduler
from furiosa_opt_vllm.decoder.cache.manager import PREFILLER, Manager, publish
from furiosa_opt_vllm.decoder.config.offloading import Preset
from furiosa_opt_vllm.decoder.scheduler import (
    DEPTH_COHORT,
    DEPTH_MAX_AGE,
    PATIENCE,
    WAVE,
    AsyncScheduler,
)

pytestmark = pytest.mark.usefixtures("platform_env")

CHIPS = 2
# Cache blocks of each chip, and tokens of each block.
RUN, BLOCK = 4096, 16


def scheduler(
    checkpoint: Path,
    rows: int,
    scheduled: int | None = None,
    *,
    threshold: int = 0,
    **section: object,
) -> AsyncScheduler:
    """The scheduler of a server that puts tails first: its decoder launches `rows` rows, its
    command line caps a step at `scheduled`, if at all, and `section` sets more of its options."""
    config: VllmConfig = EngineArgs(
        model=str(checkpoint),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=2048,
        max_num_batched_tokens=8192,
        max_num_scheduled_tokens=scheduled,
        long_prefill_token_threshold=threshold,
        max_num_seqs=2048,
        additional_config={"furiosa": {"tails": True, "floor": 0, **section}},
    ).create_engine_config()
    publish(config, CHIPS, rows=rows)
    config.cache_config.num_gpu_blocks = CHIPS * RUN
    layer = KVCacheLayerConfig(
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        spec=AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=16, dtype=torch.bfloat16),
    )
    cache = KVCacheConfig(
        num_blocks=CHIPS * RUN,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup.from_layers({"layer": layer})],
    )
    init_none_hash(sha256)
    return AsyncScheduler(
        config,
        cache,
        StructuredOutputManager(config),
        *resolve_kv_cache_block_sizes(cache, config),
    )


def request(name: str, tokens: int) -> Request:
    """A request of `tokens` prompt tokens that no other's prefix shares."""
    return Request(
        request_id=name,
        prompt_token_ids=random.Random(name).choices(range(1000), k=tokens),
        sampling_params=SamplingParams(temperature=0, max_tokens=512, ignore_eos=True),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def step(made: AsyncScheduler) -> SchedulerOutput:
    """The next step, whose completed rows each return a token."""
    output = made.schedule()
    names = list(output.num_scheduled_tokens)
    _ = made.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=names,
            sampled_token_ids=[
                [7]
                if made.requests[name].num_computed_tokens >= made.requests[name].num_prompt_tokens
                else []
                for name in names
            ],
        ),
    )
    return output


def loads(made: AsyncScheduler, output: SchedulerOutput) -> list[int]:
    """The rows `output` runs on each chip."""
    manager = made.kv_cache_manager
    assert isinstance(manager, Manager)
    rows = [0] * CHIPS
    for name, count in output.num_scheduled_tokens.items():
        rows[manager.owners[name]] += count
    return rows


def decoding(made: AsyncScheduler) -> None:
    """Runs `made` until each chip decodes 100 requests."""
    for at in range(100 * CHIPS):
        made.add_request(request(f"decode-{at}", BLOCK + 1))
    for _ in range(10):
        if loads(made, step(made)) == [100, 100]:
            return
    pytest.fail("the requests never all decoded in one step")


@pytest.mark.parametrize(
    ("rows", "scheduled", "expected"),
    [
        (8 * WAVE, None, [WAVE, 2 * WAVE, 3 * WAVE, 4 * WAVE, 4 * WAVE]),
        (8 * WAVE, 4 * WAVE, [WAVE, 2 * WAVE, 2 * WAVE]),
        (384, None, [128, 192, 192]),
    ],
    ids=["waves", "capped", "tiles"],
)
def test_prompts_climb_one_wave_a_step(
    rows: int, scheduled: int | None, expected: list[int], served: Path
) -> None:
    """Beside decode rows, long prompts first fill the wave the busiest chip already runs, then one
    more each step they wait, up to a chip's share of the launch or of the step's cap. A share of
    less than two waves goes by tiles, then whole."""
    made = scheduler(served, rows, scheduled)
    decoding(made)
    for at in range(CHIPS):
        made.add_request(request(f"prompt-{at}", 1800))

    assert [loads(made, step(made)) for _ in expected] == [[count] * CHIPS for count in expected]


def test_a_burst_opens_each_chips_whole_share(served: Path) -> None:
    """With a burst, the first steps of each period let prompts fill every wave at once, but only
    while enough requests wait."""
    burst = {"active": 1, "period": 2, "waiting": CHIPS}
    made = scheduler(served, 8 * WAVE, burst=burst)
    decoding(made)
    while made.steps % 2 == 0:
        _ = step(made)
    for at in range(CHIPS):
        made.add_request(request(f"prompt-{at}", 1800))

    assert loads(made, step(made)) == [4 * WAVE] * CHIPS
    # The prompts run now, so none waits, and the next step keeps them to the waves.
    assert max(loads(made, step(made))) < 4 * WAVE


@pytest.mark.parametrize(
    ("burst", "waves"),
    [(None, 4), ({"active": 1, "period": 10, "waiting": 100}, 3)],
    ids=["no-burst", "between-bursts"],
)
def test_deferred_prompt_climbs_to_its_chips_share(
    burst: dict[str, int] | None, waves: int, served: Path
) -> None:
    """A prompt that waited long takes its chip's whole share, less the wave a server with bursts
    leaves to them."""
    made = scheduler(served, 8 * WAVE, threshold=200, burst=burst)
    decoding(made)
    while made.steps % 10 != 5:
        _ = step(made)
    prompt = request("long-prompt", 1800)
    made.add_request(prompt)
    made.begin([1] * CHIPS, [made.rows - 1] * CHIPS)
    made.deferred[prompt.request_id] = 10 * PATIENCE
    assert made.rows == 4 * WAVE and not made.bursting
    assert made.allowed(0, prompt) == waves * WAVE - 1


def test_loads_start_while_every_chip_is_full(served: Path) -> None:
    """A load takes no rows, so it starts on a full or capped chip."""
    from types import SimpleNamespace
    from typing import cast

    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

    made = scheduler(served, 8 * WAVE, threshold=200)
    prompt = request("long-prompt", 1800)
    made.begin([1] * CHIPS, [made.rows - 1] * CHIPS)
    made.connector = cast("KVConnectorBase_V1", cast("object", SimpleNamespace()))
    assert made.loads(prompt)
    made.full = set(range(CHIPS))
    assert made.closed(prompt) == (set(), False)

    plain = scheduler(served, 8 * WAVE, threshold=200, cap="always")
    plain.begin([0] * CHIPS, [])
    plain.connector = cast("KVConnectorBase_V1", cast("object", SimpleNamespace()))
    plain_prompt = request("plain-prompt", 1800)
    assert plain.loads(plain_prompt)
    plain.chips = [plain.rows] * CHIPS
    assert plain.capped() == set(range(CHIPS))
    assert plain.closed(plain_prompt) == (set(), False)
    plain.full = set(range(CHIPS))
    assert plain.closed(plain_prompt) == (set(), False)
    plain.cold.add(plain_prompt.request_id)
    assert not plain.loads(plain_prompt)
    assert plain.closed(plain_prompt) == (set(range(CHIPS)), False)


def test_refuses_a_burst_longer_than_its_period() -> None:
    with pytest.raises(ValidationError, match="active <= period"):
        _ = Burst(active=3, period=2, waiting=1)


def test_takes_every_block_from_the_requests_chip(served: Path) -> None:
    """A request's blocks lie on its owner alone, a shared prefix is found there, and all return."""
    made = scheduler(served, 8 * WAVE)
    manager = made.kv_cache_manager
    assert isinstance(manager, Manager)
    free = [manager.queue.available(chip) for chip in range(CHIPS)]
    first, again, other = request("shared", 400), request("shared", 400), request("other", 400)
    again.request_id = "again"
    made.add_request(first)
    _ = step(made)
    owner = manager.owners[first.request_id]
    made.add_request(again)
    made.add_request(other)
    output = step(made)

    assert manager.owners == {"shared": owner, "again": owner, "other": 1 - owner}
    # A whole hit leaves its last block to compute, for a token.
    assert output.num_scheduled_tokens["again"] == BLOCK
    for name, chip in manager.owners.items():
        (blocks,) = manager.get_block_ids(name)
        assert {block // RUN for block in blocks} == {chip}
    made.finish_requests(["shared", "again", "other"], RequestStatus.FINISHED_ABORTED)
    for _ in range(3):
        _ = made.schedule()
    assert [manager.queue.available(chip) for chip in range(CHIPS)] == free


def test_places_prompts_by_the_rows_a_decode_server_runs(
    served: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decode server counts a prompt toward its chip by at most the chip's share of a step."""

    def decode_preset(_config: VllmConfig) -> Preset:
        return Preset.DECODE

    monkeypatch.setattr(decoder_scheduler, "preset", decode_preset)
    manager = scheduler(served, 8 * WAVE).kv_cache_manager
    assert isinstance(manager, Manager)
    assert manager.loads.step == 4 * WAVE


def test_single_long_prompt_respects_per_chip_rows(served: Path) -> None:
    """A lone chip-owned prompt never exceeds its chip's row capacity without prefix caching."""
    per_chip_rows = 512
    launch_rows = CHIPS * per_chip_rows
    prompt_tokens = 4096
    blocks_per_chip = 2048
    config: VllmConfig = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        max_num_scheduled_tokens=launch_rows,
        long_prefill_token_threshold=0,
        enable_prefix_caching=False,
        max_num_seqs=64,
        additional_config={"furiosa": {"tails": True, "floor": 0}},
    ).create_engine_config()
    publish(config, CHIPS, rows=launch_rows)
    config.cache_config.num_gpu_blocks = CHIPS * blocks_per_chip
    layer = KVCacheLayerConfig(
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        spec=AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=16, dtype=torch.bfloat16),
    )
    cache = KVCacheConfig(
        num_blocks=CHIPS * blocks_per_chip,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup.from_layers({"layer": layer})],
    )
    init_none_hash(sha256)
    made = AsyncScheduler(
        config,
        cache,
        StructuredOutputManager(config),
        *resolve_kv_cache_block_sizes(cache, config),
    )
    req = Request(
        request_id="solo-long",
        prompt_token_ids=random.Random("solo-long").choices(range(1000), k=prompt_tokens),
        sampling_params=SamplingParams(temperature=0, max_tokens=4, ignore_eos=True),
        pooling_params=None,
        block_hasher=None,
    )
    made.add_request(req)
    scheduled_total = 0
    for _ in range(32):
        out = step(made)
        count = out.num_scheduled_tokens.get("solo-long", 0)
        assert 0 < count <= per_chip_rows
        scheduled_total += count
        if req.num_computed_tokens >= prompt_tokens:
            break
    assert scheduled_total >= prompt_tokens
    for _ in range(3):
        out = step(made)
        assert out.num_scheduled_tokens.get("solo-long") == 1


def test_buddy_reuses_evictable_half_slot_before_free_page() -> None:
    """A half-page buddy reuses a cached half-slot on a live page before taking a fresh page."""
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock

    from furiosa_opt_vllm.decoder.cache.manager import Buddy

    blocks = [KVCacheBlock(i) for i in range(13)]
    buddy = Buddy(blocks, chip=0, run=13, packed_from=5)
    first, second = buddy.take(1, 2, None)
    assert buddy.live_pages == 1
    free_before = len(buddy.free_pages)

    second.block_hash = BlockHashWithGroupId(b"slot1")
    buddy.release(second)
    assert buddy.live_pages == 1
    assert len(buddy.evictable_half) == 1

    reused = buddy.take(1, 1, None)[0]
    assert reused is second
    assert buddy.live_pages == 1
    assert len(buddy.free_pages) == free_before
    assert first.block_id != reused.block_id


def test_external_computed_blocks_use_class_one_half_blocks(served: Path) -> None:
    """External computed block allocation on a class-1 group routes through the half-page buddy."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from furiosa_opt_vllm.decoder.cache.manager import Classes

    run, packed_from = 25, 9
    config: VllmConfig = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=16,
    ).create_engine_config()
    config.cache_config.num_gpu_blocks = CHIPS * run
    layer0 = KVCacheLayerConfig(
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        spec=AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=16, dtype=torch.bfloat16),
    )
    layer1 = KVCacheLayerConfig(
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        spec=AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=16, dtype=torch.bfloat16),
    )
    cache = KVCacheConfig(
        num_blocks=CHIPS * run,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"l0": layer0}),
            KVCacheGroup.from_layers({"l1": layer1}),
        ],
    )
    init_none_hash(sha256)
    base = KVCacheManager(
        kv_cache_config=cache,
        max_model_len=2048,
        scheduler_block_size=BLOCK,
        hash_block_size=BLOCK,
        enable_caching=True,
        enable_kv_cache_events=False,
    )
    classes = Classes(
        groups=(0, 1),
        places=((1, packed_from), (packed_from, run)),
        units=(2, 1),
    )
    manager = Manager.install(
        base,
        CHIPS,
        step=None,
        eviction="lru",
        margin=lambda _req, _chip: 0,
        reserved=lambda: [0] * (CHIPS + 1),
        whole=False,
        classes=classes,
    )
    req = request("ext-half", 2 * BLOCK)
    single = manager.coordinator.single_type_managers[1]
    with manager.queue.on(0):
        single.allocate_external_computed_blocks(req.request_id, 0, 2 * BLOCK)
    allocated = single.req_to_blocks[req.request_id]
    assert len(allocated) == 2
    assert all(blk.block_id >= packed_from for blk in allocated)
    assert manager.queue.buddies is not None
    assert manager.queue.buddies[0].live_pages == 1


def test_buddy_pool_resets_prefix_cache_when_idle() -> None:
    """A buddy half-page pool resets its prefix cache when idle and refuses while busy."""
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    from furiosa_opt_vllm.decoder.cache.manager import Classes, split

    chips, pages = 8, 16
    run = pages + 2 * (pages - 1)
    pool = BlockPool(num_gpu_blocks=chips * run, enable_caching=True, hash_block_size=4)
    queue = split(
        pool,
        chips,
        Classes(places=((0, pages), (pages, run)), groups=(0, 1), units=(1, 2)),
    )

    assert pool.reset_prefix_cache()
    held: list[KVCacheBlock] = []
    for chip in range(chips):
        for group in (0, 1):
            queue.group = group
            with queue.on(chip):
                held.extend(pool.get_new_blocks(2))
    assert not pool.reset_prefix_cache()
    pool.free_blocks(held)
    assert pool.reset_prefix_cache()


def test_loads_tally_skips_steady_running_requests() -> None:
    """Steady 1-row running requests settle out of `Loads.variable` so `tally` stays O(1)."""
    from vllm.v1.request import RequestStatus

    from furiosa_opt_vllm.decoder.cache.manager import Loads

    tracked = Loads(chips=2, step=64)
    req = request("r0", 8)
    tracked.add(req, 0)
    assert tracked.rows == [0, 0] and tracked.prompts == [8, 0]
    assert "r0" in tracked.variable

    req.status = RequestStatus.RUNNING
    req.num_computed_tokens = 8
    tracked.settle()
    tracked.tally()
    assert tracked.rows == [1, 0] and tracked.prompts == [0, 0]
    assert not tracked.variable

    tracked.settle()
    assert not tracked.dirty
    tracked.drop("r0")
    assert tracked.rows == [0, 0] and tracked.requests == [0, 0]


def test_allocate_slots_starts_quiet_held_from_nonzero_window(served: Path) -> None:
    """`allocate_slots` tracks the first live sliding-window block without rescanning nulls."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.request import RequestStatus

    from furiosa_opt_vllm.decoder.cache.manager import Classes

    block_size, window_size = 4, 8
    config: VllmConfig = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=4,
    ).create_engine_config()
    config.cache_config.num_gpu_blocks = 64
    layer = KVCacheLayerConfig(
        manager_config=ManagerConfig(
            SlidingWindowManager,
            SlidingWindowManager.Params(sliding_window=window_size),
        ),
        spec=AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.bfloat16,
        ),
    )
    cache = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup.from_layers({"sw": layer})],
    )
    init_none_hash(sha256)
    base = KVCacheManager(
        kv_cache_config=cache,
        max_model_len=256,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=False,
        enable_kv_cache_events=False,
    )
    manager = Manager.install(
        base,
        chips=1,
        step=None,
        eviction="lru",
        margin=lambda _req, _chip: 0,
        reserved=lambda: [0, 0],
        whole=False,
        classes=Classes(groups=(0,), places=((1, 64),)),
    )
    req = request("sw-req", 32)
    req.status = RequestStatus.RUNNING
    assert manager.allocate_slots(req, 32) is not None
    req.num_computed_tokens = 32
    req.append_output_token_ids(1)

    assert manager.allocate_slots(req, 1) is not None
    assert manager.quiet is not None
    first_quiet = manager.quiet["sw-req"]
    sw_mgr = manager.coordinator.single_type_managers[0]
    rblks = sw_mgr.req_to_blocks["sw-req"]
    null = sw_mgr._null_block  # pyright: ignore[reportPrivateUsage]
    expected_first = next(i for i, blk in enumerate(rblks) if blk is not null)
    assert expected_first > 0
    assert first_quiet.held == [expected_first]

    req.num_computed_tokens = 33
    for step_idx in range(4):
        req.append_output_token_ids(2 + step_idx)
        assert manager.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1
    second_quiet = manager.quiet["sw-req"]
    rblks = sw_mgr.req_to_blocks["sw-req"]
    expected_second = next(i for i, blk in enumerate(rblks) if blk is not null)
    assert expected_second > expected_first
    assert second_quiet.held == [expected_second]


def test_burst_mode_paces_admissions_and_async_kv_loads(served: Path) -> None:
    """Burst mode caps new admissions and async KV loads per step in FIFO order while non-burst
    mode admits all fitting waiting requests in one step."""
    from types import SimpleNamespace
    from typing import cast

    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

    burst = {"active": 1, "period": 10, "waiting": 100}
    paced = scheduler(served, 8 * WAVE, burst=burst)
    assert paced.section.burst is not None
    paced.begin([0] * CHIPS, [])
    for idx in range(20):
        paced.add_request(request(f"w-{idx:02d}", BLOCK))

    first, _, _, _, _ = paced._schedule_waiting_fast(  # pyright: ignore[reportPrivateUsage]
        token_budget=8192,
        input_budget=8192,
        long_prefill_token_threshold=0,
        num_scheduled_tokens={},
    )
    assert [req.request_id for req in first] == [f"w-{idx:02d}" for idx in range(12)]
    assert [req.request_id for req in paced.waiting] == [f"w-{idx:02d}" for idx in range(12, 20)]

    paced.begin([0] * CHIPS, [])
    second, _, _, _, _ = paced._schedule_waiting_fast(  # pyright: ignore[reportPrivateUsage]
        token_budget=8192,
        input_budget=8192,
        long_prefill_token_threshold=0,
        num_scheduled_tokens={},
    )
    assert [req.request_id for req in second] == [f"w-{idx:02d}" for idx in range(12, 20)]
    assert not paced.waiting

    plain = scheduler(served, 8 * WAVE)
    assert plain.section.burst is None
    plain.begin([0] * CHIPS, [])
    for idx in range(20):
        plain.add_request(request(f"p-{idx:02d}", BLOCK))

    unpaced, _, _, _, _ = plain._schedule_waiting_fast(  # pyright: ignore[reportPrivateUsage]
        token_budget=8192,
        input_budget=8192,
        long_prefill_token_threshold=0,
        num_scheduled_tokens={},
    )
    assert [req.request_id for req in unpaced] == [f"p-{idx:02d}" for idx in range(20)]
    assert not plain.waiting

    async_paced = scheduler(served, 8 * WAVE, burst=burst)
    async_paced.begin([0] * CHIPS, [])
    for idx in range(20):
        async_paced.add_request(request(f"a-{idx:02d}", 2 * BLOCK))

    def matched(_req: Request, _local: int) -> tuple[int, bool]:
        return (BLOCK, True)

    def after_alloc(_req: Request, _blocks: object, _ext: int) -> None:
        return None

    def loaded_groups(_req: Request) -> tuple[int, ...]:
        return ()

    connector = cast(
        "KVConnectorBase_V1",
        cast(
            "object",
            SimpleNamespace(
                supports_divergent_local_hybrid_hits=False,
                get_num_new_matched_tokens=matched,
                get_loaded_kv_cache_group_ids=loaded_groups,
                update_state_after_alloc=after_alloc,
            ),
        ),
    )
    async_paced.connector = connector

    _ = async_paced._schedule_waiting_fast(  # pyright: ignore[reportPrivateUsage]
        token_budget=8192,
        input_budget=8192,
        long_prefill_token_threshold=0,
        num_scheduled_tokens={},
    )
    loading = [
        req.request_id
        for req in async_paced.kv_holding_waiting
        if req.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    ]
    remaining = [req.request_id for req in async_paced.waiting]
    assert loading == [f"a-{idx:02d}" for idx in range(12)]
    assert remaining == [f"a-{idx:02d}" for idx in range(12, 20)]

    ready_holding = scheduler(served, 8 * WAVE, burst=burst)
    ready_holding.begin([0] * CHIPS, [])
    for idx in range(16):
        ready_holding.kv_holding_waiting.add_request(request(f"hr-{idx:02d}", BLOCK))
    for idx in range(14):
        ready_holding.add_request(request(f"wc-{idx:02d}", BLOCK))
    drained, _, _, _, _ = ready_holding._schedule_waiting_fast(  # pyright: ignore[reportPrivateUsage]
        token_budget=8192,
        input_budget=8192,
        long_prefill_token_threshold=0,
        num_scheduled_tokens={},
    )
    assert [req.request_id for req in drained] == [
        *(f"hr-{idx:02d}" for idx in range(16)),
        *(f"wc-{idx:02d}" for idx in range(12)),
    ]
    assert not ready_holding.kv_holding_waiting
    assert [req.request_id for req in ready_holding.waiting] == ["wc-12", "wc-13"]

    capped = scheduler(served, 8 * WAVE, burst=burst)
    capped.begin([0] * CHIPS, [])
    holding_limit = 16 * CHIPS
    for idx in range(holding_limit - 3):
        held = request(f"hc-{idx:02d}", BLOCK)
        held.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        capped.kv_holding_waiting.add_request(held)
    for idx in range(6):
        capped.add_request(request(f"ac-{idx:02d}", 2 * BLOCK))
    capped.connector = connector
    _ = capped._schedule_waiting_fast(  # pyright: ignore[reportPrivateUsage]
        token_budget=8192,
        input_budget=8192,
        long_prefill_token_threshold=0,
        num_scheduled_tokens={},
    )
    assert len(capped.kv_holding_waiting) == holding_limit
    assert [req.request_id for req in capped.waiting] == [f"ac-{idx:02d}" for idx in range(3, 6)]

    capped.begin([1] * CHIPS, [WAVE] * CHIPS)
    closed_chips, short = capped.closed(request("ac-probe", 2 * BLOCK))
    assert closed_chips == set()
    assert not short

    fallthrough = scheduler(served, 8 * WAVE, burst=burst)
    fallthrough.begin([0] * CHIPS, [])
    for idx in range(25):
        held = request(f"h-{idx:02d}", BLOCK)
        held.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        fallthrough.kv_holding_waiting.add_request(held)
    fallthrough.add_request(request("w-ready", BLOCK))
    admitted, _, _, _, _ = fallthrough._schedule_waiting_fast(  # pyright: ignore[reportPrivateUsage]
        token_budget=8192,
        input_budget=8192,
        long_prefill_token_threshold=0,
        num_scheduled_tokens={},
    )
    assert [req.request_id for req in admitted] == ["w-ready"]


def test_balance_prefill_seals_cohorts_and_respects_depth_age(served: Path) -> None:
    """Prefill balancing seals alternating depth cohorts up to `DEPTH_COHORT` and promotes
    ready held requests once they age past `DEPTH_MAX_AGE`."""
    made = scheduler(served, 8 * WAVE, tails=False, cap="always")
    made.begin([0] * CHIPS, [])

    cold = request("cold-0", 512)
    made.cold.add(cold.request_id)
    made.waiting.add_request(cold)
    depths = [16 * (1 + ((idx * 7) % 13)) for idx in range(DEPTH_COHORT + 2)]
    for idx, depth in enumerate(depths):
        made.waiting.add_request(request(f"c-{idx:03d}", depth))

    made._balance_prefill()  # pyright: ignore[reportPrivateUsage]
    queued = list(made.waiting)
    assert queued[0].request_id == "cold-0"
    assert [r.num_prompt_tokens for r in queued[1 : 1 + DEPTH_COHORT]] == sorted(
        depths[:DEPTH_COHORT]
    )
    assert [r.request_id for r in queued[1 + DEPTH_COHORT :]] == [
        f"c-{DEPTH_COHORT:03d}",
        f"c-{DEPTH_COHORT + 1:03d}",
    ]

    before = [r.request_id for r in made.waiting]
    made._balance_prefill()  # pyright: ignore[reportPrivateUsage]
    assert [r.request_id for r in made.waiting] == before

    for _ in range(1 + DEPTH_COHORT):
        _ = made.waiting.pop_request()
    made.waiting.add_request(request("next-short", 64))
    made.waiting.add_request(request("next-long", 512))
    made._balance_prefill()  # pyright: ignore[reportPrivateUsage]
    assert [r.num_prompt_tokens for r in made.waiting] == sorted(
        [depths[DEPTH_COHORT], depths[DEPTH_COHORT + 1], 64, 512], reverse=True
    )

    while made.waiting:
        _ = made.waiting.pop_request()
    running = request("run", 256)
    running.num_computed_tokens = 0
    made.running.append(running)
    loading = request("h-loading", 128)
    loading.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    for req in (
        request("h-64", 64),
        request("h-192", 192),
        request("h-512", 512),
        request("h-384", 384),
        loading,
    ):
        made.kv_holding_waiting.add_request(req)

    made.steps = 10
    made._balance_prefill()  # pyright: ignore[reportPrivateUsage]
    assert [r.request_id for r in made.kv_holding_waiting] == [
        "h-192",
        "h-64",
        "h-384",
        "h-512",
        "h-loading",
    ]

    made._kv_ready_since["h-512"] = 10  # pyright: ignore[reportPrivateUsage]
    for name in ("h-64", "h-192", "h-384"):
        made._kv_ready_since[name] = 10 + DEPTH_MAX_AGE - 1  # pyright: ignore[reportPrivateUsage]
    made.steps = 10 + DEPTH_MAX_AGE
    made._balance_prefill()  # pyright: ignore[reportPrivateUsage]
    assert [r.request_id for r in made.kv_holding_waiting] == [
        "h-512",
        "h-192",
        "h-64",
        "h-384",
        "h-loading",
    ]


def test_lead_sorts_tails_first_in_async_kv_waiting(served: Path) -> None:
    """`lead` moves tail requests ahead of longer prompts in `async_kv_waiting`."""
    made = scheduler(served, 8 * WAVE, tails=True)
    made.begin([1] * CHIPS, [WAVE] * CHIPS)

    long_a = request("long-a", 512)
    tail_a = request("tail-a", 512)
    tail_a.kv_transfer_params = {PREFILLER: "p0"}
    long_b = request("long-b", 256)
    tail_b = request("tail-b", 256)
    tail_b.kv_transfer_params = {PREFILLER: "p0"}
    for req in (long_a, tail_a, long_b, tail_b):
        made.async_kv_waiting.add_request(req)

    made.lead([])
    assert [r.request_id for r in made.async_kv_waiting] == [
        "tail-a",
        "tail-b",
        "long-a",
        "long-b",
    ]
