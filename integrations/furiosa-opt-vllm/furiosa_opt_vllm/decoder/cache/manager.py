"""vLLM's manager of a decoder's cache blocks: it allocates each request on one chip where the cache
keeps each block on one, and keeps the tails of sliding windows that later prompts resume from.

- A request runs on the chip that holds its blocks, its owner: `Chips` splits vLLM's free queue and
  prefix map by chip, and `Manager` allocates each request from its owner's part.
- `Placement` picks the owner once, by the rows each chip runs a step (`Loads`), the request's
  cached prefix there and the free blocks. A request no chip can hold waits without an owner.
- The scheduler installs `Manager` when the worker stated such a cache (`publish`) before vLLM built
  the scheduler from the same config; otherwise vLLM allocates as it does.
- `WindowManager` pages each group with a sliding window, whichever manager allocates.
- `PREFILLER` and `DECODER` are `kv_transfer_params` roles of vLLM's OffloadingConnector P2P
  contract, as llm-d's sidecar sets them: a decode request names its prefill server, a prefill
  request its decode server, and either may name a server to pull a cached prefix from."""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, cast, final

from typing_extensions import override
from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import ManagerConfig
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator, Sequence

    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashWithGroupId, KVCacheBlock
    from vllm.v1.request import Request

PREFILLER: Final = "remote_prefiller"
DECODER: Final = "remote_decoder"


def handed(request: Request) -> bool:
    """Whether another server completed `request`'s prompt for this one to load."""
    return PREFILLER in (request.kv_transfer_params or {})


def local_prefill(request: Request) -> bool:
    """Whether this server still computes a prompt it will also decode, by the client's word."""
    return (request.kv_transfer_params or {}).get(
        "local_prefill"
    ) is True and request.num_computed_tokens < request.num_prompt_tokens


# The `additional_config` key under which the worker states its decoder's `Launch`.
KEY: Final = "furiosa_spread"


@dataclass(frozen=True, slots=True)
class Classes:
    """A partitioned cache's block classes: each class's `(start, end)` range in a chip's run,
    each vLLM group's class index, and `(unit_pages, unit_slots)` when packed half-page blocks
    dynamically share physical pages with whole-page blocks."""

    places: tuple[tuple[int, int], ...]
    groups: tuple[int, ...]
    units: tuple[int, int] | None = None


class Launch(NamedTuple):
    """What one launch of a decoder over `chips` chips holds: `rows` over all of them, `pieces`
    prompt chunks on each, and optional `classes` for a partitioned cache."""

    chips: int
    rows: int | None = None
    pieces: int | None = None
    classes: Classes | None = None


def publish(
    config: VllmConfig,
    chips: int,
    *,
    rows: int | None = None,
    pieces: int | None = None,
    classes: Classes | None = None,
) -> None:
    """States that the cache keeps each block on one of `chips` chips, for the scheduler vLLM builds
    next from `config`."""
    raw = None if classes is None else (classes.places, classes.groups, classes.units)
    cast("dict[str, object]", config.additional_config)[KEY] = (chips, rows, pieces, raw)


def published(config: VllmConfig) -> Launch | None:
    """What `publish` stated in `config`, `None` where every chip holds every block."""
    stated = cast("dict[str, object]", config.additional_config).get(KEY)
    if not isinstance(stated, tuple):
        return None
    if len(stated) == 4:
        chips, rows, pieces, raw = stated
        classes = None if raw is None else Classes(*raw)
        return Launch(chips, rows, pieces, classes)
    return Launch(*stated)


@dataclass(slots=True)
class Quiet:
    """Per-request bounds within which a 1-token decode step allocates and frees no KV blocks."""

    slots: list[int]
    processed: list[int]
    held: list[int]
    least: int
    first: int
    frontiers: deque[int] | None = None
    cached: int = -1
    rounded: int = -1


class Manager(KVCacheManager):
    """vLLM's cache manager over `Chips`.

    - A step's blocks join the prefix cache once its output arrived, so no request reads a block a
      step may still write, and a step that fails publishes nothing.
    - Under `resume` eviction a finished request keeps the window tails a later prompt resumes from
      as long as its history: they are evicted right after it, those a resumed request passed
      first, and its blocks past the last resume position return uncached."""

    queue: Chips  # pyright: ignore[reportUninitializedInstanceVariable]
    loads: Loads  # pyright: ignore[reportUninitializedInstanceVariable]
    placement: Placement  # pyright: ignore[reportUninitializedInstanceVariable]
    eviction: Literal["lru", "resume"]  # pyright: ignore[reportUninitializedInstanceVariable]
    exits: Exits  # pyright: ignore[reportUninitializedInstanceVariable]
    # The tokens each request's blocks are cached through, and the step vLLM rounds them down to.
    cached: dict[str, int]  # pyright: ignore[reportUninitializedInstanceVariable]
    rounding: int  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each group's block size and the positions its window keeps, `None` for a full one; empty when
    # a group follows another rule. And the computed tokens up to which each running request's
    # next row takes and frees no block (`still`).
    edges: list[tuple[int, int | None]]  # pyright: ignore[reportUninitializedInstanceVariable]
    steady: dict[str, int]  # pyright: ignore[reportUninitializedInstanceVariable]
    # Every chip's blocks that prefills in flight still take, in its last place those of no chip.
    reserved: Callable[[], list[int]]  # pyright: ignore[reportUninitializedInstanceVariable]
    shared: int  # pyright: ignore[reportUninitializedInstanceVariable]
    quiet: dict[str, Quiet] | None  # pyright: ignore[reportUninitializedInstanceVariable]
    frontiers: dict[str, deque[int]]  # pyright: ignore[reportUninitializedInstanceVariable]
    rounded: dict[str, int]  # pyright: ignore[reportUninitializedInstanceVariable]
    rows: object  # pyright: ignore[reportUninitializedInstanceVariable]
    taken: dict[str, int]  # pyright: ignore[reportUninitializedInstanceVariable]
    stale: set[str]  # pyright: ignore[reportUninitializedInstanceVariable]
    searched: object  # pyright: ignore[reportUninitializedInstanceVariable]
    non_unit: object  # pyright: ignore[reportUninitializedInstanceVariable]
    _fast_sw: (  # pyright: ignore[reportUninitializedInstanceVariable]
        tuple[
            int,
            SlidingWindowManager | WindowManager,
            int,
            int,
            KVCacheBlock,
            dict[str, list[KVCacheBlock]],
            tuple[int, ...],
        ]
        | None
    )

    @classmethod
    def install(
        cls,
        manager: KVCacheManager,
        chips: int,
        *,
        step: int | None,
        eviction: Literal["lru", "resume"],
        margin: Callable[[Request, int], int],
        reserved: Callable[[], list[int]],
        whole: bool,
        classes: Classes | None = None,
    ) -> Manager:
        """Turns `manager`, before it allocates a block, into one of `chips` chips' owners."""
        manager.__class__ = cls
        made, coordinator = cast("Manager", manager), manager.coordinator
        made.queue = split(manager.block_pool, chips, classes)
        if classes is not None:
            for index, single in enumerate(coordinator.single_type_managers):
                for attr in ("allocate_new_blocks", "allocate_external_computed_blocks"):
                    allocate = cast("Callable[..., object] | None", getattr(single, attr, None))
                    if allocate is None:
                        continue

                    def scoped(
                        *args: object,
                        _index: int = index,
                        _allocate: Callable[..., object] = allocate,
                        **kwargs: object,
                    ) -> object:
                        before, made.queue.group = made.queue.group, _index
                        try:
                            return _allocate(*args, **kwargs)
                        finally:
                            made.queue.group = before

                    setattr(single, attr, scoped)
        made.loads = Loads(chips, step)
        made.placement = Placement(
            coordinator,
            made.queue,
            made.loads,
            super(cls, made).get_computed_blocks,
            margin,
            whole=whole,
        )
        made.eviction = eviction
        made.reserved = reserved
        made.cached, made.steady = {}, {}
        made.edges = edges(coordinator.single_type_managers)
        partial = coordinator.enable_partial_hash_hits
        lookahead = made.block_pool.num_hash_lookahead_tokens
        made.rounding = 1 if partial or lookahead else coordinator.scheduler_block_size
        made.shared = coordinator.scheduler_block_size
        made.quiet = {} if classes is not None and made.edges else None
        made.frontiers = defaultdict(deque)
        made.rounded = {}
        made.rows = None
        made.taken = {}
        made.stale = set()
        made.searched = None
        made.non_unit = None
        made._fast_sw = None
        if made.quiet is not None:
            best_fg: tuple[int, int, SlidingWindowManager | WindowManager, int] | None = None
            for idx, (single, (size, kept)) in enumerate(
                zip(coordinator.single_type_managers, made.edges, strict=True)
            ):
                if kept is not None and isinstance(single, (SlidingWindowManager, WindowManager)):
                    if best_fg is None or size < best_fg[0]:
                        best_fg = (size, idx, single, kept)
            if best_fg is not None:
                f_size, f_idx, f_single, f_kept = best_fg
                others = tuple(i for i in range(len(made.edges)) if i != f_idx)
                made._fast_sw = (
                    f_idx,
                    f_single,
                    f_size,
                    f_kept,
                    f_single._null_block,  # pyright: ignore[reportPrivateUsage]
                    f_single.req_to_blocks,
                    others,
                )
        made.exits = Exits(coordinator.scheduler_block_size, made.block_pool.hash_block_size)
        for single in coordinator.single_type_managers:
            if isinstance(single, WindowManager):
                single.exits = made.exits
        return made

    @property
    def owners(self) -> dict[str, int]:
        return self.placement.owners

    @override
    def new_step_starts(self) -> None:
        super().new_step_starts()
        self.loads.settle()
        self.placement.bare = None

    @override
    def get_num_cached_tokens(self, request: Request) -> int:
        return max(self.hits(request))

    def hits(self, request: Request) -> list[int]:
        """Each chip's cached prefix tokens of `request`."""
        return [self.placement.search(request, chip)[1] for chip in range(len(self.queue.queues))]

    @override
    def get_computed_blocks(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int]:
        owner = self.placement.place(request)
        if max_cache_hit_length is None:
            blocks, tokens, junction = self.placement.search(request, owner)
        else:
            with self.queue.on(owner):
                blocks, tokens, junction = super().get_computed_blocks(
                    request, max_cache_hit_length
                )
        return blocks, tokens, self.exits.keep(request, junction)

    @override
    def get_computed_blocks_for_connector(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        with self.queue.on(self.placement.place(request)):
            return super().get_computed_blocks_for_connector(request, max_cache_hit_length)

    @override
    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> KVCacheBlocks | None:
        """vLLM's allocation on the request's owner; refuses a request no chip can hold. Blocks are
        never cached here: `cache_blocks` runs once their step's output arrived."""
        name, computed = request.request_id, request.num_computed_tokens
        single = num_new_tokens == 1 and not num_lookahead_tokens
        if single and computed < self.steady.get(name, 0):
            num_toks = len(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
            frontier = computed + 1
            self.frontiers[name].append(frontier if frontier < num_toks else num_toks)
            return self.empty_kv_cache_blocks
        if (owner := self.owners.get(name)) is None:
            owner = self.placement.place(request)
            if name not in self.owners:
                return None
        if reserved_blocks:
            # vLLM reserves every chip's prefills in flight, of which the owner's alone take there.
            held = self.reserved()
            reserved_blocks -= sum(held) - held[owner] - held[-1]
        self.queue.owner = owner
        try:
            allocated = super().allocate_slots(
                request,
                num_new_tokens,
                num_new_computed_tokens,
                new_computed_blocks,
                num_lookahead_tokens,
                num_external_computed_tokens,
                delay_cache_blocks=True,
                num_encoder_tokens=num_encoder_tokens,
                full_sequence_must_fit=full_sequence_must_fit,
                reserved_blocks=reserved_blocks,
                has_scheduled_reqs=has_scheduled_reqs,
                skip_zeroing_group_ids=skip_zeroing_group_ids,
            )
        finally:
            self.queue.owner = None
        if allocated is not None and num_new_tokens > 0:
            num_toks = len(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
            frontier = computed + num_new_tokens
            self.frontiers[name].append(frontier if frontier < num_toks else num_toks)
        if single and allocated is not None and request.status is RequestStatus.RUNNING:
            processed = max(0, computed - request.num_in_flight_tokens)
            self.steady[name] = self.still(computed + 1, processed)
            if self.quiet is not None:
                managers = self.coordinator.single_type_managers
                prev = self.quiet.get(name)
                slots: list[int] = []
                proc_bounds: list[int] = []
                held_idx: list[int] = []
                inf_int = 10**18
                for g, (mgr, (size, kept)) in enumerate(zip(managers, self.edges, strict=True)):
                    rblks = mgr.req_to_blocks.get(name)
                    if rblks is None:
                        slots.append(-(-(computed + 1) // size) * size)
                        held_idx.append(0)
                        proc_bounds.append(
                            ((processed - kept) // size + 1) * size + kept
                            if kept is not None
                            else inf_int
                        )
                    else:
                        n_b = len(rblks)
                        slots.append(n_b * size)
                        if kept is None:
                            held_idx.append(0)
                            proc_bounds.append(inf_int)
                        elif isinstance(mgr, (SlidingWindowManager, WindowManager)):
                            null = mgr._null_block  # pyright: ignore[reportPrivateUsage]
                            first_i = (
                                prev.held[g]
                                if prev is not None and prev.held[g] <= n_b
                                else max(0, (processed - kept) // size)
                            )
                            if first_i > n_b:
                                first_i = n_b
                            while first_i < n_b and rblks[first_i] is null:
                                first_i += 1
                            held_idx.append(first_i)
                            proc_bounds.append(
                                (first_i + 1) * size + kept if first_i < n_b else inf_int
                            )
                        else:
                            held_idx.append(0)
                            proc_bounds.append(((processed - kept) // size + 1) * size + kept)
                self.quiet[name] = Quiet(
                    slots=slots,
                    processed=proc_bounds,
                    held=held_idx,
                    least=min(slots),
                    first=min(proc_bounds),
                    frontiers=self.frontiers[name],
                    cached=-1 if prev is None else prev.cached,
                    rounded=-1 if prev is None else prev.rounded,
                )
        elif not single and self.quiet is not None:
            _ = self.quiet.pop(name, None)
        if allocated is not None and not computed and self.eviction == "resume":
            start = num_new_computed_tokens + num_external_computed_tokens
            if start:
                self.resume(request, start)
        return allocated

    def decode_batch(
        self,
        items: list[tuple[int, Request, Quiet, int, int, int]],
        new_block_ids: list[tuple[list[int], ...] | None],
        *,
        push_frontiers: bool = True,
    ) -> bool:
        """Batch 1-token decode allocations for the fast path of `NarrowScheduler`."""
        empty = self.empty_kv_cache_blocks
        frontiers = self.frontiers
        fast_sw = self._fast_sw
        block_pool = self.block_pool
        n_mgr = len(self.edges)
        if fast_sw is not None and block_pool.metrics_collector is None:
            fg, f_single, f_block, f_kept, f_null, f_req_blocks, f_others = fast_sw
            f_record = f_single._record_new_block_ids  # pyright: ignore[reportPrivateUsage]
            f_new_ids = f_single.new_block_ids
            f_partial = f_single._partial_hit_reqs  # pyright: ignore[reportPrivateUsage]
            owners = self.owners
            queue = self.queue
            steady = self.steady
            get_new = block_pool.get_new_blocks
            free_blks = block_pool.free_blocks
            len_fn = len
            inf_int = 10**18
            for slot, req, quiet, _comp, need, processed in items:
                rid = req.request_id
                q_proc, q_slots, q_held = quiet.processed, quiet.slots, quiet.held
                qp_fg = q_proc[fg]
                qs_fg = q_slots[fg]
                p_fg = processed >= qp_fg
                s_fg = need > qs_fg
                if (
                    (p_fg or s_fg)
                    and (not p_fg or processed < qp_fg + f_block)
                    and (not s_fg or need <= qs_fg + f_block)
                    and not (f_partial and rid in f_partial)
                ):
                    only_fg = True
                    for og in f_others:
                        if processed >= q_proc[og] or need > q_slots[og]:
                            only_fg = False
                            break
                    if only_fg and (blocks := f_req_blocks.get(rid)) is not None:
                        if p_fg and s_fg:
                            first = q_held[fg]
                            if first < len_fn(blocks):
                                blk = blocks[first]
                                if not blk.is_null and blk.ref_cnt == 1 and blk.block_hash is None:
                                    blocks[first] = f_null
                                    blocks.append(blk)
                                    bid = blk.block_id
                                    if f_record:
                                        f_new_ids.append(bid)
                                    new_qs = qs_fg + f_block
                                    q_slots[fg] = new_qs
                                    quiet.least = min(q_slots)
                                    nxt, n_b = first + 1, len_fn(blocks)
                                    while nxt < n_b and blocks[nxt] is f_null:
                                        nxt += 1
                                    q_held[fg] = nxt
                                    q_proc[fg] = (
                                        (nxt + 1) * f_block + f_kept if nxt < n_b else inf_int
                                    )
                                    quiet.first = min(q_proc)
                                    steady[rid] = min(quiet.least, quiet.first)
                                    if push_frontiers:
                                        num_toks = len_fn(req._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                                        frontiers[rid].append(need if need < num_toks else num_toks)
                                    if n_mgr == 4 and fg == 2:
                                        new_block_ids[slot] = ([], [], [bid], [])
                                    else:
                                        new_block_ids[slot] = tuple(
                                            [bid] if g == fg else [] for g in range(n_mgr)
                                        )
                                    continue
                        elif s_fg and not p_fg:
                            owner = owners[rid]
                            queue.owner = owner
                            queue.group = fg
                            try:
                                blk = get_new(1)[0]
                            except ValueError:
                                return False
                            finally:
                                queue.group = None
                                queue.owner = None
                            blocks.append(blk)
                            bid = blk.block_id
                            if f_record:
                                f_new_ids.append(bid)
                            q_slots[fg] = qs_fg + f_block
                            quiet.least = min(q_slots)
                            steady[rid] = min(quiet.least, quiet.first)
                            if push_frontiers:
                                num_toks = len_fn(req._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                                frontiers[rid].append(need if need < num_toks else num_toks)
                            if n_mgr == 4 and fg == 2:
                                new_block_ids[slot] = ([], [], [bid], [])
                            else:
                                new_block_ids[slot] = tuple(
                                    [bid] if g == fg else [] for g in range(n_mgr)
                                )
                            continue
                        elif p_fg and not s_fg:
                            first = q_held[fg]
                            if first < len_fn(blocks) and not blocks[first].is_null:
                                blk = blocks[first]
                                blocks[first] = f_null
                                free_blks([blk])
                                nxt, n_b = first + 1, len_fn(blocks)
                                while nxt < n_b and blocks[nxt] is f_null:
                                    nxt += 1
                                q_held[fg] = nxt
                                q_proc[fg] = (nxt + 1) * f_block + f_kept if nxt < n_b else inf_int
                                quiet.first = min(q_proc)
                                steady[rid] = min(quiet.least, quiet.first)
                                if push_frontiers:
                                    num_toks = len_fn(req._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                                    frontiers[rid].append(need if need < num_toks else num_toks)
                                continue
                _ = steady.pop(rid, None)
                blks = self.allocate_slots(req, 1, num_lookahead_tokens=0)
                if blks is None:
                    return False
                if not push_frontiers:
                    fq = frontiers.get(rid)
                    if fq:
                        _ = fq.pop()
                if blks is not empty:
                    groups = blks.blocks
                    for group in groups:
                        if group:
                            new_block_ids[slot] = tuple(
                                [block.block_id for block in grp] if grp else [] for grp in groups
                            )
                            break
            return True
        for slot, req, _quiet, _comp, _need, _processed in items:
            _ = self.steady.pop(req.request_id, None)
            blks = self.allocate_slots(req, 1, num_lookahead_tokens=0)
            if blks is None:
                return False
            if not push_frontiers:
                fq = frontiers.get(req.request_id)
                if fq:
                    _ = fq.pop()
            if blks is not empty:
                groups = blks.blocks
                for group in groups:
                    if group:
                        new_block_ids[slot] = tuple(
                            [block.block_id for block in grp] if grp else [] for grp in groups
                        )
                        break
        return True

    def still(self, computed: int, processed: int) -> int:
        """The computed tokens below which one more row changes no block of a request that holds
        slots for `computed` tokens and freed what its windows passed at `processed`."""
        bounds = [-(-computed // size) * size for size, _ in self.edges]
        bounds += [
            ((processed - kept) // size + 1) * size + kept
            for size, kept in self.edges
            if kept is not None
        ]
        return min(bounds, default=0)

    @override
    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        name = request.request_id
        before = self.cached.get(name, 0)
        if num_computed_tokens <= before:
            return
        self.cached[name] = num_computed_tokens
        rounded = num_computed_tokens // self.rounding
        self.rounded[name] = rounded
        if self.quiet is not None and (quiet := self.quiet.get(name)) is not None:
            quiet.cached = num_computed_tokens
            quiet.rounded = rounded
        if rounded > before // self.rounding:
            super().cache_blocks(request, num_computed_tokens)
        if self.enable_caching and before < request.num_prompt_tokens <= num_computed_tokens:
            self.exits.record(request)

    @override
    def free(self, request: Request) -> None:
        if self.eviction == "resume":
            self.uncache(request)
        super().free(request)
        if self.eviction == "resume":
            refresh(self.block_pool, self.tails(request, self.positions(request)))
        self.forget(request.request_id)

    @override
    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """vLLM's blocks of a finished request whose last step may still run, after its resume
        tails: vLLM frees them in reverse once that step ended, so the tails leave last."""
        tails: list[KVCacheBlock] = []
        if self.eviction == "resume":
            self.uncache(request)
            tails = self.tails(request, self.positions(request))
            self.block_pool.touch(tails)
        blocks = super().pop_blocks_for_free(request)
        self.forget(request.request_id)
        return [*tails, *blocks]

    def unplace(self, name: str) -> None:
        """Takes a request that holds no block off its chip, to be placed anew."""
        self.placement.drop(name)
        _ = self.exits.kept.pop(name, None)

    def forget(self, name: str) -> None:
        self.unplace(name)
        self.placement.forget(name)
        _ = self.steady.pop(name, None)
        _ = self.cached.pop(name, None)
        _ = self.rounded.pop(name, None)
        _ = self.frontiers.pop(name, None)
        if self.quiet is not None:
            _ = self.quiet.pop(name, None)

    def resume(self, request: Request, position: int) -> None:
        """`request` resumes at `position` of a cached prefix: it keeps the tails there, and the
        others of the `TAIL` positions below are evicted first."""
        self.exits.kept.setdefault(request.request_id, Kept()).resumed = position
        step = self.exits.block
        below, positions = position // step * step, self.positions(request)
        passed = {below - back for back in range(step, TAIL + 1, step) if below > back}
        keeps = {block.block_id for block in self.tails(request, positions)}
        self.block_pool.deprioritize_blocks(
            block
            for block in self.tails(request, passed - positions)
            if block.block_id not in keeps
        )

    def tails(self, request: Request, positions: Iterable[int]) -> list[KVCacheBlock]:
        """The owner's cached blocks of the windowed groups that a resume at `positions` reads."""
        owner = self.owners.get(request.request_id)
        hashes, hashed = request.block_hashes, self.exits.hashed
        found: dict[int, KVCacheBlock] = {}
        if owner is None:
            return []
        with self.queue.on(owner):
            for group, single in enumerate(self.coordinator.single_type_managers):
                if not isinstance(single, WindowManager):
                    continue
                size = single.block_size
                params = cast("SlidingWindowManager.Params", single.manager_config.params)
                # vLLM's contiguous blocks a hit of a sliding window needs before its boundary.
                need = -(-(params.sliding_window - 1) // size)
                for end in (position // size for position in positions):
                    for index in range(max(0, end - need), end):
                        at = (index + 1) * size // hashed - 1
                        if at < len(hashes) and (
                            held := self.block_pool.get_cached_block(hashes[at], [group])
                        ):
                            found[held[0].block_id] = held[0]
        return list(found.values())

    def positions(self, request: Request) -> set[int]:
        """The positions whose tails `request` keeps (`Exits.positions`)."""
        lookahead = self.block_pool.num_hash_lookahead_tokens
        return self.exits.positions(
            request,
            replay_boundaries(request.num_prompt_tokens, num_hash_lookahead_tokens=lookahead),
        )

    def uncache(self, request: Request) -> None:
        """Uncaches the blocks only `request` holds past the last position whose tails it keeps,
        which no later hit reaches."""
        managers = self.coordinator.single_type_managers
        if not any(isinstance(single, WindowManager) for single in managers):
            return
        last = max(self.positions(request), default=0)
        evicted: set[int] = set()
        for single in managers:
            if type(single).prefix_cacheable(single.manager_config):
                blocks = single.req_to_blocks.get(request.request_id, ())
                evicted.update(
                    block.block_id
                    for block in blocks[-(-last // single.block_size) :]
                    if block.ref_cnt == 1 and block.block_hash is not None and not block.is_null
                )
        self.block_pool.evict_blocks(evicted)


def edges(managers: Iterable[SingleTypeKVCacheManager]) -> list[tuple[int, int | None]]:
    found: list[tuple[int, int | None]] = []
    for single in managers:
        if type(single) is FullAttentionManager:
            found.append((single.block_size, None))
        elif type(single) in (SlidingWindowManager, WindowManager, AlignedManager):
            params = cast("SlidingWindowManager.Params", single.manager_config.params)
            kept = params.sliding_window - 1 + params.extra_retained_tokens
            found.append((single.block_size, kept))
        else:
            return []
    return found


# The rows a request's cached-prefix chip may carry past the least loaded chip and still take it.
BAND: Final = 8
# Row tile width of a chip launch: a prefix never moves a request across a tile's edge.
TILE: Final = 32
# The share of a chip's blocks below which its free blocks are scarce.
SCARCE: Final = 0.15


class Verdict(NamedTuple):
    """The blocks a chip had to `spare` past a request's need, and the blocks it had `lost` and
    `gained` then. While `found` and `shape` stay, the chip has since at least `spare` less its
    losses and at most `spare` more its gains."""

    found: Found
    shape: tuple[int, int]
    spare: int
    lost: int
    gained: int


@final
class Placement:
    """The chip of each request, chosen once a chip can hold it and kept until its blocks return.

    A launch runs as long as its busiest chip's rows, so a request goes to the chip that leaves the
    busiest chip the fewest rows, then the one with the fewest rows of its own, the longest cached
    prefix and the most free blocks. A chip that cannot hold the request comes last, and among
    decode rows on scarce blocks the free blocks come before the rows."""

    def __init__(
        self,
        coordinator: KVCacheCoordinator,
        queue: Chips,
        loads: Loads,
        search: Callable[[Request], Found],
        margin: Callable[[Request, int], int],
        *,
        whole: bool,
    ) -> None:
        self.coordinator = coordinator
        self.queue = queue
        self.loads = loads
        # vLLM's prefix lookup, on the chip `Chips.on` names.
        self.lookup = search
        # The blocks a chip keeps free past a request, and whether it must hold the whole prompt.
        self.margin = margin
        self.whole = whole
        self.owners: dict[str, int] = {}
        self.verdicts: dict[tuple[str, int], Verdict] = {}
        # The last hitless request's need, the same on every chip.
        self.bare: tuple[str, tuple[int, int], int] | None = None
        # The chips the scheduler found full this step, which a new request takes only when no
        # other chip can, and the chip it moves a request off.
        self.closed: set[int] = set()
        self.barred: int | None = None

    def place(self, request: Request) -> int:
        """The request's chip. A request no chip may take still names the best one, unowned."""
        name = request.request_id
        if (known := self.owners.get(name)) is not None:
            return known
        loads, chips = self.loads, range(len(self.queue.queues))
        loads.tally()
        found = [self.search(request, chip) for chip in chips]
        hits = [held[1] for held in found]
        fit = [self.fits(request, chip, found[chip]) for chip in chips]
        added = [loads.of(request, hit) for hit in hits]
        budgets = loads.budgets
        decoding = max(added) <= 1
        if not budgets:
            base = [loads.runs(chip) for chip in chips]
            after = [loads.runs(chip, added[chip]) for chip in chips]
        else:
            base = [loads.rows[chip] + (0 if decoding else loads.prompts[chip]) for chip in chips]
            after = [base[chip] + added[chip] for chip in chips]
        prompts = loads.prompts if budgets else [0] * len(chips)
        opened = self.opened(request, hits, fit)
        free = [self.queue.available(chip) for chip in chips]
        scarce = bool(budgets) and decoding and min(free) < SCARCE * self.queue.run

        def busiest(chip: int) -> int:
            return max(after[at] if at == chip else base[at] for at in chips)

        def rank(chip: int) -> tuple[int, ...]:
            refused = (chip == self.barred, not fit[chip], not opened[chip])
            over = loads.step is not None and after[chip] > loads.step
            own = (after[chip], prompts[chip], -hits[chip])
            if scarce:
                return (*refused, over, tiles(after[chip]), -free[chip], busiest(chip), *own)
            return (*refused, busiest(chip), over, *own, -free[chip])

        chosen = min(chips, key=rank)
        if loads.step is not None:
            holder = max(
                chips,
                key=lambda chip: (
                    opened[chip],
                    hits[chip],
                    -tiles(after[chip]),
                    -busiest(chip),
                    -after[chip],
                ),
            )
            band = min(BAND, budgets[holder]) if budgets else BAND
            if (
                opened[holder]
                and fit[holder] >= fit[chosen]
                and hits[holder] > hits[chosen]
                and (not budgets or budgets[holder] > 0)
                and after[holder] <= after[chosen] + band
                and tiles(after[holder]) <= tiles(after[chosen])
            ):
                chosen = holder
        if chosen != self.barred:
            self.owners[name] = chosen
            loads.add(request, chosen)
        return chosen

    def opened(self, request: Request, hits: list[int], fit: list[bool]) -> list[bool]:
        """The chips that may take `request`: the open ones, for a prompt this server also decodes
        those that compute no other such prompt."""
        allowed = [chip != self.barred for chip in range(len(hits))]
        cached = any(hits) and self.barred is None and not self.loads.budgets
        if cached:
            return allowed
        opened = [room and chip not in self.closed for chip, room in enumerate(allowed)]
        if not any(opened):
            opened = allowed
        if local_prefill(request):
            busy = {chip for held, chip in self.loads.placed.values() if local_prefill(held)}
            idle = [room and fit[chip] and chip not in busy for chip, room in enumerate(opened)]
            if any(idle):
                return idle
        return opened

    def search(self, request: Request, chip: int) -> Found:
        """`chip`'s cached prefix of `request`."""
        cached = self.coordinator.block_pool.cached_block_hash_to_block
        assert isinstance(cached, Cached)
        name, shape = request.request_id, (request.num_tokens, len(request.block_hashes))
        if (known := cached.known(name, chip, shape)) is not None:
            return known
        cached.reading = set()
        try:
            with self.queue.on(chip):
                found = self.lookup(request)
            cached.keep(name, chip, shape, found)
        finally:
            cached.reading = None
        return found

    def fits(self, request: Request, chip: int, found: Found) -> bool:
        """Whether `chip` holds the blocks `request` takes past `found`, with its margin free."""
        verdict = self.verdicts.get((request.request_id, chip))
        margin, shape = self.margin(request, chip), shaped(request)
        if (known := self.stands(verdict, chip, found, shape, margin)) is not None:
            return known
        need, queue = self.need(request, chip, found), self.queue
        self.verdicts[request.request_id, chip] = Verdict(
            found, shape, queue.available(chip) - need, queue.lost[chip], queue.gained[chip]
        )
        return queue.fits_needs(chip, need + margin)

    def stands(
        self,
        verdict: Verdict | None,
        chip: int,
        found: Found,
        shape: tuple[int, int],
        margin: int,
    ) -> bool | None:
        """What `verdict` still tells, `None` once the chip's blocks moved past it."""
        if verdict is None or verdict.found is not found or verdict.shape != shape:
            return None
        if verdict.spare - (self.queue.lost[chip] - verdict.lost) >= margin:
            return True
        if verdict.spare + (self.queue.gained[chip] - verdict.gained) < margin:
            return False
        return None

    def refused(self, request: Request, closed: Iterable[int]) -> bool:
        """Whether every chip but the `closed` ones is known to lack `request`'s blocks."""
        cached = self.coordinator.block_pool.cached_block_hash_to_block
        assert isinstance(cached, Cached)
        name, shape = request.request_id, (request.num_tokens, len(request.block_hashes))
        for chip in set(range(len(self.queue.queues))).difference(closed):
            found, verdict = cached.known(name, chip, shape), self.verdicts.get((name, chip))
            if found is None or verdict is None:
                return False
            margin = self.margin(request, chip)
            if self.stands(verdict, chip, found, shaped(request), margin) is not False:
                return False
        return True

    def need(self, request: Request, chip: int, found: Found) -> int:
        """The new blocks `request` takes on `chip` past `found`: a full group its whole prompt's, a
        windowed one the most it holds at once."""
        blocks, tokens, _ = found
        name, shape = request.request_id, shaped(request)
        if not tokens and self.bare is not None and self.bare[:2] == (name, shape):
            return self.bare[2]
        coordinator, managers = self.coordinator, self.coordinator.single_type_managers
        end = max(request.num_tokens, tokens + 1)
        granule = coordinator.scheduler_block_size
        if handed(request):
            # A load fills the prompt to its last block, below which windowed groups skip.
            computed, reach = max(tokens, (end - 1) // granule * granule), end
        else:
            step = self.loads.of(request, tokens)
            if self.loads.step is None and self.loads.budgets:
                step = min(step, max(granule, *self.loads.budgets))
            computed, reach = tokens, min(end, tokens + step)

        def counts(until: int, *, capped: bool = False) -> list[int]:
            prefill = max(request.num_prompt_tokens, request.num_tokens - 1)
            return [
                single.get_num_blocks_to_allocate(
                    name,
                    until,
                    held,
                    computed,
                    tokens,
                    until,
                    apply_admission_cap=capped,
                    prefill_end=prefill if capped and coordinator.retention_interval == 0 else 0,
                )
                for single, held in zip(managers, blocks.blocks, strict=True)
            ]

        def pages_for(per_group: list[int]) -> int:
            if self.queue.buddies is None or self.queue.classes is None:
                return sum(per_group)
            classes = self.queue.classes.groups
            whole = sum(n for g, n in enumerate(per_group) if classes[g] == 0)
            halves = sum(n for g, n in enumerate(per_group) if classes[g] == 1)
            return whole + (halves + 1) // 2

        with self.queue.on(chip):
            full = counts(end)
            step = full if reach == end else counts(reach)
            per_group = [
                part if single.get_num_skipped_tokens(end) else count
                for count, part, single in zip(full, step, managers, strict=True)
            ]
            need = pages_for(per_group)
            if self.whole and reach < end:
                need = max(need, pages_for(counts(end, capped=True)))
        if not tokens:
            self.bare = (name, shape, need)
        return need

    def drop(self, name: str) -> None:
        """Takes `name` off its chip."""
        self.loads.drop(name)
        _ = self.owners.pop(name, None)

    def forget(self, name: str) -> None:
        """Drops what is known of `name` on every chip."""
        cached = self.coordinator.block_pool.cached_block_hash_to_block
        assert isinstance(cached, Cached)
        for chip in range(len(self.queue.queues)):
            _ = self.verdicts.pop((name, chip), None)
            cached.forget(name, chip)


def shaped(request: Request) -> tuple[int, int]:
    return request.num_tokens, request.num_computed_tokens


def tiles(rows: int) -> int:
    return -(-rows // TILE)


@final
class Loads:
    """Each chip's rows, counted once a step when a request is placed, then as requests come and go.

    A prompt another server completed counts one row, any other request its uncomputed tokens, at
    most `step`, its rows a step (`Section.owner_rows`)."""

    def __init__(self, chips: int, step: int | None) -> None:
        self.step = step
        # The prompt rows the scheduler gives each chip this step; none while no chip decodes.
        self.budgets: list[int] = []
        # Each placed request with its chip, and each chip's count of them.
        self.placed: dict[str, tuple[Request, int]] = {}
        self.requests = [0] * chips
        # The chips' loads of one row, and their prompts' loads of more.
        self.rows = [0] * chips
        self.prompts = [0] * chips
        self.counted: dict[str, int] = {}
        # Placed requests whose load may still change between steps (not steady 1-row running).
        self.variable: set[str] = set()
        self.dirty = False

    def of(self, request: Request, computed: int | None = None) -> int:
        """The rows `request` adds to a chip where `computed` of its tokens are cached."""
        done = request.num_computed_tokens if computed is None else computed
        if done < request.num_prompt_tokens and handed(request):
            return 1
        left = request.num_tokens - done
        if left <= 0 and request.status is RequestStatus.RUNNING:
            return 1
        return left if self.step is None else min(left, self.step)

    def settle(self) -> None:
        """Marks variable requests to be recounted on next tally; steady 1-row decode stays O(1)."""
        if self.variable:
            self.dirty = True

    def tally(self) -> None:
        if not self.dirty:
            return
        self.dirty = False
        rows, prompts, counted = self.rows, self.prompts, self.counted
        placed = self.placed
        settled: list[str] = []
        for name in self.variable:
            entry = placed.get(name)
            if entry is None:
                settled.append(name)
                continue
            request, chip = entry
            started = request.status is not RequestStatus.WAITING or request.num_computed_tokens
            new_load = self.of(request) if started else 0
            old_load = counted.get(name, 0)
            if new_load != old_load:
                if old_load > 1:
                    prompts[chip] -= old_load
                elif old_load:
                    rows[chip] -= old_load
                counted[name] = new_load
                if new_load > 1:
                    prompts[chip] += new_load
                elif new_load:
                    rows[chip] += new_load
            if (
                new_load == 1
                and request.status is RequestStatus.RUNNING
                and request.num_computed_tokens >= request.num_prompt_tokens
            ):
                settled.append(name)
        for name in settled:
            self.variable.discard(name)

    def count(self, name: str, chip: int, load: int) -> None:
        self.counted[name] = load
        (self.prompts if load > 1 else self.rows)[chip] += load

    def add(self, request: Request, chip: int) -> None:
        self.tally()
        name = request.request_id
        self.placed[name] = (request, chip)
        self.requests[chip] += 1
        load = self.of(request)
        self.count(name, chip, load)
        if not (
            load == 1
            and request.status is RequestStatus.RUNNING
            and request.num_computed_tokens >= request.num_prompt_tokens
        ):
            self.variable.add(name)

    def drop(self, name: str) -> None:
        self.variable.discard(name)
        if (held := self.placed.pop(name, None)) is None:
            return
        chip = held[1]
        self.requests[chip] -= 1
        load = self.counted.pop(name, 0)
        if load > 1:
            self.prompts[chip] -= load
        elif load:
            self.rows[chip] -= load

    def runs(self, chip: int, load: int = 0) -> int:
        """The rows `chip` runs a step with one more request of `load` rows: its prompts' together
        at most its budget."""
        rows, prompts = self.rows[chip], self.prompts[chip]
        if load > 1:
            prompts += load
        else:
            rows += load
        if self.budgets and self.step is not None:
            prompts = min(prompts, self.budgets[chip])
        return rows + prompts


# A chip's cached prefix of a request: its blocks, its tokens and its junction.
Found = tuple["KVCacheBlocks", int, int]


@final
class Buddy:
    """Per-chip dynamic buddy allocator over physical pages `1..packed_from` shared between
    class-0 whole-page blocks (`1..packed_from`) and class-1 half-page blocks
    (`packed_from..run`, two slots per physical page)."""

    def __init__(self, blocks: list[KVCacheBlock], chip: int, run: int, packed_from: int) -> None:
        self.blocks = blocks
        self.base = chip * run
        self.packed_from = packed_from
        self.pages = min(packed_from - 1, (run - packed_from) // 2)
        # 0 = free, 1 = whole (class 0), 2 = half (class 1).
        self.mode = bytearray(self.pages)
        self.live = bytearray(self.pages)
        self.cached = bytearray(self.pages)
        self.free_pages = list(range(self.pages - 1, -1, -1))
        self.partial_half: list[int] = []
        self.evictable_half: list[int] = []
        self.live_pages = 0
        self.active_half = 0
        self.live_half_slots = 0
        self.queues = (FreeKVCacheBlockQueue([]), FreeKVCacheBlockQueue([]))

    def decode(self, place: int) -> tuple[int, int, int]:
        if place < self.packed_from:
            return 0, place - 1, 0
        page, slot = divmod(place - self.packed_from, 2)
        return 1, page, slot

    def block(self, klass: int, page: int, slot: int = 0) -> KVCacheBlock:
        place = (1 + page) if klass == 0 else (self.packed_from + page * 2 + slot)
        return self.blocks[self.base + place]

    @property
    def reclaimable(self) -> int:
        return self.pages - self.live_pages

    def available(self, klass: int | None) -> int:
        if klass == 1:
            return self.active_half * 2 - self.live_half_slots + self.reclaimable * 2
        return self.reclaimable

    def fits(self, need: int) -> bool:
        return need <= self.reclaimable

    def _mark_live(self, klass: int, page: int, slot: int) -> None:
        bit = 1 << slot
        if self.live[page] == 0:
            self.live_pages += 1
            if klass == 1:
                self.active_half += 1
        self.live[page] |= bit
        if klass == 1:
            self.live_half_slots += 1
            if self.live[page] == 1 or self.live[page] == 2:
                if (self.live[page] | self.cached[page]) != 3:
                    self.partial_half.append(page)

    def _clear_live(self, klass: int, page: int, slot: int) -> None:
        bit = 1 << slot
        if not (self.live[page] & bit):
            return
        self.live[page] &= ~bit
        if klass == 1:
            self.live_half_slots -= 1
        if self.live[page] == 0:
            self.live_pages -= 1
            if klass == 1:
                self.active_half -= 1

    def take(
        self, klass: int, count: int, evict: Callable[[KVCacheBlock], object] | None
    ) -> list[KVCacheBlock]:
        taken: list[KVCacheBlock] = []
        while len(taken) < count:
            if klass == 1:
                got = self._take_half(evict)
            else:
                got = self._take_whole(evict)
            if got is None:
                raise ValueError(f"Not enough free blocks for class {klass}")
            taken.append(got)
        return taken

    def _take_whole(self, evict: Callable[[KVCacheBlock], object] | None) -> KVCacheBlock | None:
        while self.free_pages:
            page = self.free_pages.pop()
            if self.mode[page] == 0 and self.live[page] == 0 and self.cached[page] == 0:
                self.mode[page] = 1
                self._mark_live(0, page, 0)
                return self.block(0, page)
        if self.queues[0].num_free_blocks:
            blk = self.queues[0].popleft()
            _, page, _ = self.decode(blk.block_id - self.base)
            self.cached[page] = 0
            self._mark_live(0, page, 0)
            return blk
        # Reclaim a half-page buddy whose both slots are unreferenced.
        q1 = self.queues[1]
        for _ in range(q1.num_free_blocks):
            blk = q1.popleft()
            _, page, slot = self.decode(blk.block_id - self.base)
            if self.live[page] != 0:
                q1.append(blk)
                continue
            other = self.block(1, page, 1 - slot)
            if self.cached[page] & (1 << (1 - slot)):
                q1.remove(other)
            if evict is not None:
                if blk.block_hash is not None:
                    evict(blk)
                if other.block_hash is not None:
                    evict(other)
            self.cached[page] = 0
            self.mode[page] = 1
            self._mark_live(0, page, 0)
            return self.block(0, page)
        return None

    def _take_half(self, evict: Callable[[KVCacheBlock], object] | None) -> KVCacheBlock | None:
        while self.partial_half:
            page = self.partial_half.pop()
            if self.mode[page] != 2 or self.live[page] == 0:
                continue
            unused = ~(self.live[page] | self.cached[page]) & 3
            if unused == 0:
                continue
            slot = 0 if (unused & 1) else 1
            self._mark_live(1, page, slot)
            return self.block(1, page, slot)
        while self.evictable_half:
            page = self.evictable_half.pop()
            if self.mode[page] != 2 or self.live[page] == 0 or self.cached[page] == 0:
                continue
            slot = 0 if (self.cached[page] & 1) else 1
            blk = self.block(1, page, slot)
            self.queues[1].remove(blk)
            self.cached[page] &= ~(1 << slot)
            self._mark_live(1, page, slot)
            return blk
        while self.free_pages:
            page = self.free_pages.pop()
            if self.mode[page] == 0 and self.live[page] == 0 and self.cached[page] == 0:
                self.mode[page] = 2
                self._mark_live(1, page, 0)
                return self.block(1, page, 0)
        if self.queues[1].num_free_blocks:
            blk = self.queues[1].popleft()
            _, page, slot = self.decode(blk.block_id - self.base)
            self.cached[page] &= ~(1 << slot)
            self._mark_live(1, page, slot)
            return blk
        if self.queues[0].num_free_blocks:
            blk = self.queues[0].popleft()
            _, page, _ = self.decode(blk.block_id - self.base)
            if evict is not None and blk.block_hash is not None:
                evict(blk)
            self.cached[page] = 0
            self.mode[page] = 2
            self._mark_live(1, page, 0)
            return self.block(1, page, 0)
        return None

    def touch(self, block: KVCacheBlock) -> None:
        klass, page, slot = self.decode(block.block_id - self.base)
        self.queues[klass].remove(block)
        self.cached[page] &= ~(1 << slot)
        self._mark_live(klass, page, slot)

    def release(
        self, block: KVCacheBlock, *, front: bool = False, before_cached: bool = False
    ) -> None:
        klass, page, slot = self.decode(block.block_id - self.base)
        self._clear_live(klass, page, slot)
        if block.block_hash is not None:
            self.cached[page] |= 1 << slot
            queue = self.queues[klass]
            if front:
                queue.prepend_n([block])
            elif before_cached:
                queue.insert_before_cached([block])
            else:
                queue.append_n([block])
            if klass == 1 and self.live[page] != 0:
                self.evictable_half.append(page)
        else:
            self.cached[page] &= ~(1 << slot)
            if self.live[page] == 0 and self.cached[page] == 0:
                self.mode[page] = 0
                self.free_pages.append(page)
            elif klass == 1 and self.live[page] != 0 and (self.live[page] | self.cached[page]) != 3:
                self.partial_half.append(page)


@final
class Chips:
    """One vLLM free queue a chip, behind the interface of a single one: blocks return to their own
    chip's, and a take comes from the chip `on` names."""

    def __init__(
        self, blocks: list[KVCacheBlock], chips: int, classes: Classes | None = None
    ) -> None:
        # Each chip's blocks are an equal run of the block IDs. The first of each run is spare: its
        # tables read it as vLLM's null block.
        self.run = len(blocks) // chips
        self.classes = classes
        self.owner: int | None = None
        self.group: int | None = None
        self.evict_cached: Callable[[KVCacheBlock], object] | None = None
        self.buddies: list[Buddy] | None = None
        if classes is not None and classes.units is not None and len(classes.places) == 2:
            packed_from = classes.places[1][0]
            self.buddies = [Buddy(blocks, chip, self.run, packed_from) for chip in range(chips)]
            self.queues = [buddy.queues[0] for buddy in self.buddies]
        else:
            self.queues = [
                FreeKVCacheBlockQueue(blocks[chip * self.run + 1 : (chip + 1) * self.run])
                for chip in range(chips)
            ]
        # Blocks each chip took and returned so far, by which a `Verdict` tells whether it stands.
        self.lost = [0] * chips
        self.gained = [0] * chips
        # Blocks no chip holds, which vLLM counts as free.
        self.unowned = (
            0
            if self.buddies is not None
            else len(blocks) - 1 - sum(queue.num_free_blocks for queue in self.queues)
        )

    @contextmanager
    def on(self, chip: int) -> Generator[None]:
        """Takes and looks up blocks on `chip`."""
        before, self.owner = self.owner, chip
        try:
            yield
        finally:
            self.owner = before

    def available(self, chip: int) -> int:
        if self.buddies is not None:
            return self.buddies[chip].available(None)
        return self.queues[chip].num_free_blocks

    def fits_needs(self, chip: int, need: int | Sequence[int]) -> bool:
        if isinstance(need, int):
            if self.buddies is not None:
                return self.buddies[chip].fits(need)
            return need <= self.queues[chip].num_free_blocks
        if self.buddies is not None:
            need0 = need[0] if len(need) > 0 else 0
            need1 = need[1] if len(need) > 1 else 0
            return self.buddies[chip].fits(need0 + (need1 + 1) // 2)
        return sum(need) <= self.queues[chip].num_free_blocks

    def usage(self) -> float:
        """Fraction of physical HBM pages currently live across all chips."""
        if self.buddies is None:
            return 0.0
        total = sum(buddy.pages for buddy in self.buddies)
        return sum(buddy.live_pages for buddy in self.buddies) / total if total else 0.0

    @property
    def num_free_blocks(self) -> int:
        if self.buddies is not None:
            if self.owner is not None:
                klass = (
                    None
                    if self.group is None or self.classes is None
                    else self.classes.groups[self.group]
                )
                return self.buddies[self.owner].available(klass)
            return sum(buddy.available(None) for buddy in self.buddies)
        if self.owner is not None:
            return self.queues[self.owner].num_free_blocks
        return sum(queue.num_free_blocks for queue in self.queues) + self.unowned

    def popleft_n(self, count: int) -> list[KVCacheBlock]:
        if self.owner is None:
            raise RuntimeError("a cache that keeps each block on one chip allocates to an owner")
        self.lost[self.owner] += count
        if self.buddies is not None:
            klass = (
                0 if self.group is None or self.classes is None else self.classes.groups[self.group]
            )
            return self.buddies[self.owner].take(klass, count, self.evict_cached)
        return self.queues[self.owner].popleft_n(count)

    def remove(self, block: KVCacheBlock) -> None:
        chip = block.block_id // self.run
        self.lost[chip] += 1
        if self.buddies is not None:
            self.buddies[chip].touch(block)
            return
        self.queues[chip].remove(block)

    def append_n(self, blocks: Iterable[KVCacheBlock]) -> None:
        if self.buddies is not None:
            for block in blocks:
                chip = block.block_id // self.run
                self.buddies[chip].release(block)
                self.gained[chip] += 1
            return
        for chip, held in self.split(blocks):
            self.queues[chip].append_n(held)
            self.gained[chip] += len(held)

    def prepend_n(self, blocks: Iterable[KVCacheBlock]) -> None:
        if self.buddies is not None:
            for block in blocks:
                chip = block.block_id // self.run
                self.buddies[chip].release(block, front=True)
                self.gained[chip] += 1
            return
        for chip, held in self.split(blocks):
            self.queues[chip].prepend_n(held)
            self.gained[chip] += len(held)

    def insert_before_cached(self, blocks: Iterable[KVCacheBlock]) -> None:
        if self.buddies is not None:
            for block in blocks:
                chip = block.block_id // self.run
                self.buddies[chip].release(block, before_cached=True)
                self.gained[chip] += 1
            return
        for chip, held in self.split(blocks):
            self.queues[chip].insert_before_cached(held)
            self.gained[chip] += len(held)

    def reset_cached_head(self) -> None:
        if self.buddies is not None:
            for buddy in self.buddies:
                for queue in buddy.queues:
                    queue.reset_cached_head()
            return
        for queue in self.queues:
            queue.reset_cached_head()

    def iter_blocks_after(self, cursor: KVCacheBlock | None) -> Iterator[KVCacheBlock]:
        if self.buddies is not None:
            first = 0 if cursor is None else cursor.block_id // self.run
            for buddy in self.buddies[first:]:
                for queue in buddy.queues:
                    yield from queue.iter_blocks_after(cursor)
                    cursor = None
            return
        first = 0 if cursor is None else cursor.block_id // self.run
        for queue in self.queues[first:]:
            yield from queue.iter_blocks_after(cursor)
            cursor = None

    def split(self, blocks: Iterable[KVCacheBlock]) -> Iterable[tuple[int, list[KVCacheBlock]]]:
        """`blocks` by chip, each chip's in their order."""
        held: dict[int, list[KVCacheBlock]] = {}
        for block in blocks:
            held.setdefault(block.block_id // self.run, []).append(block)
        return held.items()


@final
class Cached(BlockHashToBlockMap):
    """One vLLM map of cached blocks a chip. A lookup reads the chip `Chips.on` names.

    It keeps each waiting request's prefix search of each chip until a key the search read changes
    there, so a request that waits many steps is searched once."""

    def __init__(self, blocks: list[KVCacheBlock], queue: Chips) -> None:
        super().__init__(blocks)
        self.queue = queue
        self.maps = [BlockHashToBlockMap(blocks) for _ in queue.queues]
        self.searches: dict[tuple[str, int], tuple[tuple[int, int], Found, set[bytes]]] = {}
        self.readers: dict[tuple[int, bytes], set[str]] = {}
        # The keys the search under way read, `None` with none under way.
        self.reading: set[bytes] | None = None

    @override
    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        if self.queue.owner is None:
            raise RuntimeError("a cache that keeps each block on one chip looks up an owner's")
        if self.reading is not None:
            self.reading.add(key)
        return self.maps[self.queue.owner].get_one_block(key)

    @override
    def contain(self, key: BlockHashWithGroupId, block_id: int) -> bool:
        return self.maps[block_id // self.queue.run].contain(key, block_id)

    @override
    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        chip = block.block_id // self.queue.run
        if self.maps[chip].get_one_block(key) is None:
            self.changed(chip, key)
        self.maps[chip].insert(key, block)

    @override
    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        chip = block_id // self.queue.run
        popped = self.maps[chip].pop(key, block_id)
        if popped is not None:
            self.changed(chip, key)
        return popped

    @override
    def __len__(self) -> int:
        return sum(map(len, self.maps))

    @override
    def clear(self) -> None:
        for held in self.maps:
            held.clear()
        self.searches.clear()
        self.readers.clear()

    def known(self, name: str, chip: int, shape: tuple[int, int]) -> Found | None:
        """The search of `chip` kept for request `name` while it had `shape` tokens and hashes."""
        search = self.searches.get((name, chip))
        return search[1] if search is not None and search[0] == shape else None

    def keep(self, name: str, chip: int, shape: tuple[int, int], found: Found) -> None:
        """Keeps the search that just read the keys of `reading`, and ends it."""
        self.forget(name, chip)
        read, self.reading = self.reading or set(), None
        self.searches[name, chip] = (shape, found, read)
        for key in read:
            self.readers.setdefault((chip, key), set()).add(name)

    def forget(self, name: str, chip: int) -> None:
        search = self.searches.pop((name, chip), None)
        for key in () if search is None else search[2]:
            if (names := self.readers.get((chip, key))) is not None:
                names.discard(name)
                if not names:
                    del self.readers[chip, key]

    def changed(self, chip: int, key: BlockHashWithGroupId) -> None:
        """Drops the searches of `chip` that read `key`."""
        for name in tuple(self.readers.get((chip, key), ())):
            self.forget(name, chip)


def split(pool: BlockPool, chips: int, classes: Classes | None = None) -> Chips:
    """Splits `pool`, before it allocates or caches a block, over `chips` chips."""
    queue = Chips(pool.blocks, chips, classes)
    queue.evict_cached = pool._maybe_evict_cached_block  # pyright: ignore[reportPrivateUsage]
    pool.free_block_queue = queue  # pyright: ignore[reportAttributeAccessIssue]
    pool.cached_block_hash_to_block = Cached(pool.blocks, queue)
    if queue.buddies is not None:
        pool.get_usage = queue.usage
        # A page holds one whole block or two halves, so an idle pool frees its pages alone: vLLM
        # resets a pool once every block but the null one is free.
        pool.num_gpu_blocks = queue.num_free_blocks + 1
    return queue


def refresh(pool: BlockPool, blocks: Sequence[KVCacheBlock]) -> None:
    """Makes each free cached block of `blocks` its chip's last to evict."""
    held = [block for block in blocks if block.ref_cnt == 0 and block.block_hash is not None]
    for block in held:
        pool.free_block_queue.remove(block)
    pool.free_block_queue.append_n(held)


# Positions before a resumable one whose block boundaries keep the windows' tails as well: in
# multi-turn traffic a next prompt leaves the last within 384 positions of its end 9 times in 10.
TAIL: Final = 384

# Positions before a prompt's end within which `Exits` learns where the next prompt leaves it.
REACH: Final = 1024

# Prompt ends `Exits` remembers, each by the blocks of its last `REACH` positions.
ENDS: Final = 1 << 18


def resumable(boundaries: Iterable[int], alignment: int) -> set[int]:
    """The positions whose tails a cached prompt keeps for `boundaries`: each one's last multiple of
    `alignment` and every multiple of the `TAIL` positions before it."""
    return {
        (boundary - back) // alignment * alignment
        for boundary in boundaries
        for back in range(0, TAIL + 1, alignment)
        if back <= boundary
    }


@final
@dataclass(slots=True)
class Kept:
    """A request's positions beside its prompt's end, 0 for none: its learned `boundary` and vLLM's
    `junction` of its latest lookup, whose tails it keeps with the `TAIL` positions before each,
    and where it `resumed`, whose tails alone it keeps."""

    boundary: int = 0
    junction: int = 0
    resumed: int = 0


@final
@dataclass(slots=True)
class Exits:
    """Where each cached prompt ends, by the hash of each block of its last `REACH` positions:
    blocks of `block` positions, hashed every `hashed`; and each waiting or running request's
    `Kept` positions."""

    block: int
    hashed: int
    ends: OrderedDict[BlockHash, int] = field(default_factory=OrderedDict)
    kept: dict[str, Kept] = field(default_factory=dict)

    def record(self, request: Request) -> None:
        """Remembers the end of `request`'s prompt, the oldest ends leaving past `ENDS`."""
        hashes = request.block_hashes
        if not hashes:
            return
        step, prompt = self.block // self.hashed, request.num_prompt_tokens
        last = min(prompt // self.block, len(hashes) // step)
        for blocks in range(max(1, last - REACH // self.block + 1), last + 1):
            self.ends[hashes[blocks * step - 1]] = prompt
            self.ends.move_to_end(hashes[blocks * step - 1])
        while len(self.ends) > ENDS:
            _ = self.ends.popitem(last=False)

    def keep(self, request: Request, junction: int) -> int:
        """The position vLLM keeps `request`'s tails at, on the device and the host tier: its
        `boundary`, else vLLM's `junction`. `Manager` keeps the device's tails at both."""
        kept = self.kept.get(request.request_id)
        if kept is None:
            kept = self.kept[request.request_id] = Kept(self.boundary(request))
        kept.junction = junction
        return kept.boundary or junction

    def reachable(self, request: Request, replay: Sequence[int]) -> list[int]:
        """vLLM's reachable boundaries of `request`, whose tails it keeps with the `TAIL` positions
        before each: its `replay` boundaries, its learned boundary and vLLM's junction."""
        kept = self.kept.get(request.request_id, Kept())
        return [*replay, *(end for end in (kept.boundary, kept.junction) if end)]

    def positions(self, request: Request, replay: Sequence[int]) -> set[int]:
        """The positions whose tails `request` keeps: its `reachable` ones and where it resumed."""
        positions = resumable(self.reachable(request, replay), self.block)
        positions.add(self.kept.get(request.request_id, Kept()).resumed // self.block * self.block)
        positions.discard(0)
        return positions

    def boundary(self, request: Request) -> int:
        """The position whose tails `request` keeps for its session's next prompt: as far before
        its prompt's end as it left the remembered prompt it follows, when that is earlier than
        `TAIL`; else 0."""
        step, prompt = self.block // self.hashed, request.num_prompt_tokens
        hashes = request.block_hashes
        for blocks in range(min(len(hashes) // step, (prompt - 1) // self.block), 0, -1):
            end = self.ends.get(hashes[blocks * step - 1])
            if end is not None:
                early = end - blocks * self.block
                break
        else:
            return 0
        resumed = (prompt - early) // self.block * self.block + self.block
        return resumed if early > TAIL and 0 < resumed < prompt else 0


class WindowManager(SlidingWindowManager):
    """vLLM's manager of a windowed group, whose requests keep the tails at their `Exits` boundaries
    beside vLLM's own.

    - vLLM shares a windowed group's cached prefix only where the group kept the window's tail, the
      blocks the next position attends to, and keeps it only where a later request can resume: a
      prompt's end, and where a request continued past a prefix that another prompt cached.
    - A multi-turn client renders the end of its last prompt again on its next turn, so the next
      prompt leaves the last one a few hundred positions before its end, where no window kept its
      tail, and the turn computes its whole history again.
    - So each such position keeps the tails at every block boundary of the `TAIL` positions before
      it too: a prompt that leaves a cached one there resumes at the last boundary before it leaves,
      from the device's blocks or the host tier's, which keeps the tails the same mask names.
    - A session whose prompts leave the last one earlier than `TAIL` leaves each about as early: a
      prompt that left the one before it there keeps the tails around the same distance before its
      own end (`Exits`), where the session's next prompt resumes.
    - A request also keeps the tails where it resumed. The tails it passed, those of the `TAIL`
      positions below that point which it does not keep, no later prompt of its session reads."""

    # The boundaries of a cache whose manager learns them (`Manager`).
    exits: Exits | None = None

    @override
    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        # vLLM's own first checks: a call that completes no block caches nothing.
        if (
            not type(self).prefix_cacheable(self.manager_config)
            or self.num_cached_block.get(request.request_id, 0) >= num_tokens // self.block_size
        ):
            return
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries
            if self.exits is None
            else self.exits.reachable(request, replay_boundaries),
        )

    @classmethod
    @override
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        block_size: int,
        manager_config: ManagerConfig,
        retention_interval: int | None = None,
        reachable_boundaries: Sequence[int] = (),
        dcp_world_size: int = 1,
        final_segment_end_block: int | None = None,
    ) -> list[bool] | None:
        """vLLM's mask of the blocks a hit can reach, with a hit at every aligned boundary of the
        `TAIL` positions before each of `reachable_boundaries` as well."""
        boundaries = (
            sorted(resumable(reachable_boundaries, alignment_tokens))
            if alignment_tokens
            else reachable_boundaries
        )
        return super().reachable_block_mask(
            start_block,
            end_block,
            alignment_tokens,
            block_size,
            manager_config,
            retention_interval,
            boundaries,
            dcp_world_size,
            final_segment_end_block,
        )


class AlignedManager(WindowManager):
    """vLLM's sliding window manager for a group whose rows read only within their own block of
    `sliding_window` positions, starting at its multiples: no cached prefix needs it."""

    @classmethod
    @override
    def prefix_cacheable(cls, config: ManagerConfig) -> bool:
        return False


def window_config(sliding_window: int, *, aligned: bool = False) -> ManagerConfig:
    """The manager of a group whose rows read their last `sliding_window` positions, or only their
    own aligned block when `aligned`."""
    return ManagerConfig(
        AlignedManager if aligned else WindowManager,
        SlidingWindowManager.Params(sliding_window=sliding_window),
    )
