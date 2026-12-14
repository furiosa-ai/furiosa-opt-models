"""vLLM's block allocation for a cache that keeps each block on one chip: each request's blocks on
the chip that holds its history, its owner, and the mirrors its rows read on the other chips.

- The engine runs a request's rows on the chip that holds its blocks, so vLLM's one free queue,
  which hands a request blocks of any chip, cannot allocate them. Each chip's blocks are an equal
  run of the block IDs; the first of each run is the chip's spare, which its tables read as the null
  block, so no request holds it. Each chip's free blocks serve its own requests.
- A step that runs more of a request's rows than a launch holds on its owner runs them on every
  chip, as prompt chunks or parted over the chips beside the step's other rows, each chip reading
  and writing the request's history in blocks of its own, its mirrors. The cache manager leases
  them from each other chip's free blocks for the blocks of every vLLM group the step's rows read
  and write, from the first block the first row's window reaches, and
  releases them once a step runs the request's rows on its owner alone, or the request ends: a
  mirror is in no block table and caches no prefix. Each step states its requests' mirrors
  (`Mirrored`): async scheduling releases them a step before the worker runs the step. It also
  names the mirrors it leased anew, which vLLM's offloading connector fences as the blocks the
  step allocates: a store still pending on such a block ends before the step writes it.
- The engine's tables share storage, so a block holds what the table that held it before wrote,
  which another table reads as its own where it wrote nothing yet. Each vLLM group names one table.
  A chip keeps the uncached blocks each group freed apart, and a group takes its own first, then
  the chip's never-written blocks, then a cached one, another group's last, so a block seldom
  changes tables. Each step names the blocks it takes anew from another table, its requests' and its
  mirrors', as vLLM names a mixed-precision cache's new blocks (`new_block_ids_to_zero`), for the
  worker to zero before its calls.
- The scheduler's cache manager takes a request's blocks from its owner's free blocks and finds its
  cached prefix among the owner's blocks alone. A launch runs as long as its busiest chip's rows,
  so a request's owner is, among the chips whose free blocks keep a reserve for each of their
  requests and the new one, the one that leaves the launch's busiest chip the fewest rows to run,
  then the one left the fewest rows of its own to run, the longest cached prefix, then the most
  free blocks: a prefix holder takes the request unless it would become the busiest chip. A
  chip's rows are its requests' loads: a prompt the prefill server completed counts one row, any
  other request its uncomputed tokens, at most a step's rows when the server sets them
  (`Section.owner_rows`), and then a chip's prompts together at most the prompt rows the
  scheduler budgets it a step (`budgets`). With them, a chip past a step's rows ranks after the
  others, and the longest cached prefix takes the request while its chip runs at most `BAND` rows
  more than the chosen one. A chip the scheduler found full this step (`closed`) takes a new
  request no chip holds a prefix of only when no other chip admits it; a prefix holder keeps its
  chip and waits. A request no chip admits gets no owner and waits, refused, until a chip's blocks
  free; the owner keeps its chip until its blocks are freed.
- A step's blocks become a cached prefix only once its output arrived: another request never
  reads a block a step may still be writing, and a step that fails publishes nothing, so the
  prefix cached before it stays the one a later request finds.
- Under `resume` eviction, a cache of windowed groups keeps a finished request's resume tails
  (`window.Exits.positions`) as long as its history: the chip evicts them right after the
  history. The tails a resumed request passed go first, and its blocks past its last resume
  position, which no hit reaches, return uncached.
- A decode step of a request allocates and frees no block of a group while its rows' slots stay
  within the blocks the group holds and the group's window passes no block it still holds: the
  manager keeps each running request's bounds of both a group (`Quiet`) from the allocation that
  last changed its blocks, and a step allocates through the managers of the groups past their
  bounds alone, none for most steps, the others' parts changing nothing.
- A cache of lanes holds its blocks in classes, each a range of places of every chip's run and the
  class of the tables whose blocks it holds: a group takes blocks of its own class alone, a request
  or a step is refused while its owner (or a chip of its mirrors) lacks the blocks of one class,
  whatever the others hold, and a chip admits a request only while each class keeps its reserve.
  The scheduler logs each chip's free blocks of each class while it serves, and warns when one
  class of a chip ran out while the other kept free blocks.
- The worker states the chips, the rows of a request a shared launch holds and the classes once it
  allocates the cache (`publish`), before vLLM starts the KV connector and builds the scheduler in
  the same process; a scheduler of a cache that keeps every block on every chip allocates as vLLM
  does.
- The worker states its decoder's launch prefix there too (`Owning.prefix`): a scheduler asks it
  how many launches a step's rows form.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias, cast, final

from typing_extensions import override
from vllm.logger import logger
from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator, replay_boundaries
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    get_max_concurrency_for_kv_cache_config,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler as VllmScheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    CrossAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from furiosa_opt_vllm import window
from furiosa_opt_vllm.additional import Section

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
    from vllm.v1.core.kv_cache_utils import BlockHash, BlockHashWithGroupId
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from furiosa_opt_engine import Prefix
    from furiosa_opt_vllm.offload.trace import Trace

# A chip's cached prefix of a request: its blocks, its tokens and its junction.
Found: TypeAlias = "tuple[KVCacheBlocks, int, int]"

# The `additional_config` key under which the worker states the chips of a cache that keeps each
# block on one chip and the most rows of a request a launch of several requests holds.
KEY = "furiosa_spread"

# A decoder's launches of a call's first chunks, open to more (`engine.Decoder.prefix`).
Prefixes: TypeAlias = Callable[[list[tuple[int, int, int]]], "Prefix"]

# The `additional_config` key of the blocks each request a chip runs keeps free there, for the
# versions of its state a step writes beside the ones it keeps: a count of the first class's
# blocks, or a count of each class's; none by default.
RESERVE = "furiosa_reserve"

# Seconds between two lines of each chip's free blocks of each class.
LOGGED: Final = 10.0

# The rows a request's cached-prefix chip may carry past the least loaded chip and still take it.
BAND: Final = 8
# Row tile width of a chip launch: prefix locality never crosses a tile edge onto a busier tile.
TILE: Final = 32
_GROUP_SUFFIX: Final[tuple[bytes, ...]] = tuple(
    group.to_bytes(4, "big", signed=False) for group in range(16)
)


# The `kv_transfer_params` roles of vLLM's OffloadingConnector P2P contract, as llm-d's sidecar
# sets them: a decode request names its prefill server, a prefill request its decode server, and
# either may name a server to pull a cached prefix from.
PREFILLER: Final = "remote_prefiller"
DECODER: Final = "remote_decoder"
ROLES: Final = frozenset((PREFILLER, DECODER, "remote_kv_source"))


def local_prefill(request: Request) -> bool:
    """A borrowed prompt still being computed on the same engine that will decode it."""
    return (request.kv_transfer_params or {}).get(
        "local_prefill"
    ) is True and request.num_computed_tokens < request.num_prompt_tokens


def handed(request: Request) -> bool:
    """Whether the prefill server completed `request`'s prompt for this server to load: the
    request names its prefill server."""
    return PREFILLER in (request.kv_transfer_params or {})


@dataclass(frozen=True, slots=True)
class Classes:
    """A cache's classes of blocks: each class's places of a chip's run, its first and its end,
    each vLLM group's class, and `(unit_pages, unit_slots)` when packed blocks dynamically share
    physical pages with unpacked blocks (`None` for static disjoint partitions)."""

    places: tuple[tuple[int, int], ...]
    groups: tuple[int, ...]
    units: tuple[int, int] | None = None

    @classmethod
    def one(cls, run: int, groups: int) -> Classes:
        """One class of a run of `run` blocks past its spare, every one of `groups` groups its."""
        return cls(((1, run),), (0,) * groups)


def publish(
    config: VllmConfig,
    chips: int,
    shared: int,
    prefix: Prefixes | None,
    classes: Classes | None = None,
    pieces: int | None = None,
) -> None:
    """States that the cache keeps each block on one of `chips` chips, that a step runs more
    than `shared` rows of a request on every chip, the decoder's launch `prefix` of a call's
    chunks (`None` for no decoder), the cache's `classes`, one of every block past a chip's
    spare when `None`, and the engine's prompt-piece limit `pieces`, for the KV connector and the
    scheduler vLLM builds next from the same `config`."""
    stated = None if classes is None else (classes.places, classes.groups, classes.units)
    cast("dict[str, Any]", config.additional_config)[KEY] = (chips, shared, stated)
    Owning.prefix = None if prefix is None else staticmethod(prefix)
    Owning.pieces = pieces


def published(config: VllmConfig) -> tuple[int, int] | None:
    """The chips and the shared rows `publish` stated in `config`, `None` for a cache that keeps
    every block on every chip."""
    stated = cast("dict[str, Any]", config.additional_config).get(KEY)
    return None if stated is None else (stated[0], stated[1])


def classes(config: VllmConfig) -> Classes | None:
    """The classes `publish` stated in `config`, `None` for one class."""
    stated = cast("dict[str, Any]", config.additional_config).get(KEY)
    if stated is None or stated[2] is None:
        return None
    raw = stated[2]
    places, groups = raw[0], raw[1]
    units = tuple(raw[2]) if len(raw) > 2 and raw[2] is not None else None
    return Classes(tuple(tuple(held) for held in places), tuple(groups), units)


@final
class Queue(FreeKVCacheBlockQueue):
    """vLLM's queue of a chip's free cached blocks of one class in eviction order."""

    num_free_blocks: int

    def appendleft(self, block: KVCacheBlock) -> None:
        """Queues `block` to be evicted first."""
        head = self.fake_free_list_head
        first = head.next_free_block
        assert first is not None
        block.prev_free_block, block.next_free_block = head, first
        head.next_free_block = first.prev_free_block = block
        self.num_free_blocks += 1


class Mode(Enum):
    """Ownership state of one contiguous `unit_pages` physical buddy on a chip."""

    FREE = 0
    UNPACKED = 1
    PACKED = 2


@dataclass(slots=True)
class Buddy:
    """Per-buddy state: active mode, last mode written, live/cached slot bitmasks, and dirty mask
    of slots whose physical pages need zeroing before their first use after a mode flip."""

    mode: Mode = Mode.FREE
    last_mode: Mode = Mode.FREE
    live: int = 0
    cached: int = 0
    dirty: int = 0


@final
class BuddyPool:
    """Per-chip dynamic buddy allocator over `1..=physical_pages` HBM pages.

    Each contiguous `unit_pages` physical pages form one buddy serving either `unit_pages` class-0
    blocks (places `1 + u * unit_pages + i`) or `unit_slots` class-1 blocks (places
    `packed_from + u * unit_slots + j`). Any trailing odd pages stay unpacked (class 0 only).
    """

    def __init__(
        self,
        blocks: list[KVCacheBlock],
        chip: int,
        run: int,
        packed_from: int,
        unit_pages: int,
        unit_slots: int,
    ) -> None:
        self.blocks = blocks
        self.base = chip * run
        self.physical_pages = packed_from - 1
        self.packed_from = packed_from
        self.unit_pages = unit_pages
        self.unit_slots = unit_slots
        self.num_buddies = self.physical_pages // unit_pages
        self.rem_start = 1 + self.num_buddies * unit_pages
        self.rem_count = packed_from - self.rem_start
        self.buddies = [Buddy() for _ in range(self.num_buddies)]
        self.free_by_mode: tuple[list[int], list[int], list[int]] = (
            list(range(self.num_buddies - 1, -1, -1)),
            [],
            [],
        )
        self.partial: tuple[list[int], list[int]] = ([], [])
        self.evictable: tuple[list[int], list[int]] = ([], [])
        self.full_mask = ((1 << unit_pages) - 1, (1 << unit_slots) - 1)
        self.rem_live = 0
        self.rem_cached = 0
        self.live_buddies = 0
        self.active_by_cls = [0, 0]
        self.live_slots = [0, 0]
        self.rem_live_count = 0
        self.releases = 0

    @staticmethod
    def mode_of(klass: int) -> Mode:
        return Mode.UNPACKED if klass == 0 else Mode.PACKED

    def decode(self, place: int) -> tuple[int, int, int]:
        """Returns `(klass, buddy_index_or_-1_for_remainder, sub_index)`."""
        if place < self.packed_from:
            if place >= self.rem_start:
                return 0, -1, place - self.rem_start
            u, sub = divmod(place - 1, self.unit_pages)
            return 0, u, sub
        u, slot = divmod(place - self.packed_from, self.unit_slots)
        return 1, u, slot

    def encode_block(self, klass: int, u: int, idx: int) -> KVCacheBlock:
        if klass == 0:
            place = self.rem_start + idx if u < 0 else 1 + u * self.unit_pages + idx
        else:
            place = self.packed_from + u * self.unit_slots + idx
        return self.blocks[self.base + place]

    def partial_free_slots(self, klass: int) -> int:
        if klass == 0:
            return (
                self.active_by_cls[0] * self.unit_pages
                - self.live_slots[0]
                + (self.rem_count - self.rem_live_count)
            )
        return self.active_by_cls[1] * self.unit_slots - self.live_slots[1]

    @property
    def reclaimable_buddies(self) -> int:
        return self.num_buddies - self.live_buddies

    def available(self, klass: int | None) -> int:
        if klass is None:
            return self.available(0)
        per = self.unit_pages if klass == 0 else self.unit_slots
        return self.partial_free_slots(klass) + self.reclaimable_buddies * per

    def fits_needs(self, need0: int, need1: int) -> bool:
        rem0 = max(0, need0 - self.partial_free_slots(0))
        rem1 = max(0, need1 - self.partial_free_slots(1))
        b0 = (rem0 + self.unit_pages - 1) // self.unit_pages
        b1 = (rem1 + self.unit_slots - 1) // self.unit_slots
        return b0 + b1 <= self.reclaimable_buddies

    @property
    def used_physical_pages(self) -> int:
        return self.live_buddies * self.unit_pages + self.rem_live_count

    def _set_live(self, klass: int, u: int, bit: int) -> bool:
        """Marks `(klass, u, bit)` live and returns whether its physical page needs zeroing."""
        if u < 0:
            self.rem_live |= bit
            self.rem_live_count += 1
            return False
        b = self.buddies[u]
        if b.live == 0:
            self.live_buddies += 1
            self.active_by_cls[klass] += 1
        b.live |= bit
        self.live_slots[klass] += 1
        dirty = bool(b.dirty & bit)
        if dirty:
            b.dirty &= ~bit
        return dirty

    def _clear_live(self, klass: int, u: int, bit: int) -> None:
        if u < 0:
            self.rem_live &= ~bit
            self.rem_live_count -= 1
            return
        b = self.buddies[u]
        b.live &= ~bit
        self.live_slots[klass] -= 1
        if b.live == 0:
            self.live_buddies -= 1
            self.active_by_cls[klass] -= 1

    def take_unused(
        self,
        klass: int,
        *,
        allow_flip: bool = True,
        groups: list[int | None] | None = None,
        group: int | None = None,
    ) -> tuple[KVCacheBlock, bool] | None:
        """Takes an unused slot from an open partial buddy, remainder page, or free buddy."""
        mode = self.mode_of(klass)
        full = self.full_mask[klass]
        partial = self.partial[klass]
        while partial:
            u = partial[-1]
            b = self.buddies[u]
            used = b.live | b.cached
            if b.mode is not mode or used == full:
                partial.pop()
                continue
            bit = ~used & -~used
            idx = bit.bit_length() - 1
            block = self.encode_block(klass, u, idx)
            if (
                groups is not None
                and (held := groups[block.block_id]) is not None
                and held != group
            ):
                break
            needs_zero = self._set_live(klass, u, bit)
            if (b.live | b.cached) == full:
                partial.pop()
            return block, needs_zero

        if klass == 0 and self.rem_count:
            rem_full = (1 << self.rem_count) - 1
            used = self.rem_live | self.rem_cached
            if used != rem_full:
                bit = ~used & -~used
                idx = bit.bit_length() - 1
                block = self.encode_block(0, -1, idx)
                if groups is None or (held := groups[block.block_id]) is None or held == group:
                    self._set_live(0, -1, bit)
                    return block, False

        if groups is not None:
            modes: tuple[Mode, ...] = (Mode.FREE,)
        elif allow_flip:
            modes = (mode, Mode.FREE, self.mode_of(1 - klass))
        else:
            modes = (mode, Mode.FREE)
        for src_mode in modes:
            stack = self.free_by_mode[src_mode.value]
            while stack:
                u = stack.pop()
                b = self.buddies[u]
                if b.mode is not Mode.FREE or b.live != 0 or b.cached != 0:
                    continue
                flipped = b.last_mode not in (Mode.FREE, mode)
                b.mode = mode
                b.last_mode = mode
                b.live = 0
                b.cached = 0
                b.dirty = (full if klass == 0 else 1) if flipped else 0
                needs_zero = self._set_live(klass, u, 1)
                if full != 1:
                    partial.append(u)
                return self.encode_block(klass, u, 0), needs_zero
        return None

    def reclaim_buddy(
        self,
        target_klass: int,
        queues: list[Queue],
        groups: list[int | None],
        members: list[list[int]],
    ) -> tuple[KVCacheBlock, bool, list[KVCacheBlock]] | None:
        """Reclaims a cached-only (`live == 0`) buddy from the same class first, then opposite."""
        target_mode = self.mode_of(target_klass)
        full = self.full_mask[target_klass]
        other_klass = 1 - target_klass
        for src_klass in (target_klass, other_klass):
            src_mode = self.mode_of(src_klass)
            evict = self.evictable[src_klass]
            while evict:
                u = evict.pop()
                b = self.buddies[u]
                if b.mode is not src_mode or b.live != 0 or b.cached == 0:
                    continue
                evicted_blocks: list[KVCacheBlock] = []
                mask = b.cached
                while mask:
                    bit = mask & -mask
                    idx = bit.bit_length() - 1
                    cb = self.encode_block(src_klass, u, idx)
                    g = groups[cb.block_id]
                    queues[members[src_klass][0] if g is None else g].remove(cb)
                    evicted_blocks.append(cb)
                    mask &= ~bit
                b.cached = 0
                flipped = b.last_mode not in (Mode.FREE, target_mode)
                b.mode = target_mode
                b.last_mode = target_mode
                b.dirty = (full if target_klass == 0 else 1) if flipped else 0
                needs_zero = self._set_live(target_klass, u, 1)
                if full != 1:
                    self.partial[target_klass].append(u)
                return self.encode_block(target_klass, u, 0), needs_zero, evicted_blocks
        return None

    def take_freed(self, block: KVCacheBlock, klass: int) -> tuple[bool, bool]:
        """Attempts to re-allocate an uncached freed block; returns `(accepted, needs_zero)`."""
        place = block.block_id - self.base
        b_klass, u, idx = self.decode(place)
        if b_klass != klass:
            return False, False
        bit = 1 << idx
        if u < 0:
            if (self.rem_live | self.rem_cached) & bit:
                return False, False
            self._set_live(0, -1, bit)
            return True, False
        b = self.buddies[u]
        mode = self.mode_of(klass)
        if b.mode is Mode.FREE and b.live == 0 and b.cached == 0:
            full = self.full_mask[klass]
            flipped = b.last_mode not in (Mode.FREE, mode)
            b.mode = mode
            b.last_mode = mode
            b.dirty = (full if klass == 0 else bit) if flipped else 0
            needs_zero = self._set_live(klass, u, bit)
            if full != 1:
                self.partial[klass].append(u)
            return True, needs_zero
        if b.mode is not mode or ((b.live | b.cached) & bit):
            return False, False
        needs_zero = self._set_live(klass, u, bit)
        return True, needs_zero

    def take_cached(self, block: KVCacheBlock) -> bool:
        """Promotes a cached (`ref_cnt == 0`) block back to live (`touch` or same-class evict)."""
        place = block.block_id - self.base
        klass, u, idx = self.decode(place)
        bit = 1 << idx
        if u < 0:
            self.rem_cached &= ~bit
            return self._set_live(0, -1, bit)
        b = self.buddies[u]
        assert b.mode is self.mode_of(klass) and (b.live & bit) == 0, (
            f"take_cached invariant: u={u} mode={b.mode} klass={klass} live={b.live} bit={bit}"
        )
        b.cached &= ~bit
        return self._set_live(klass, u, bit)

    def release(self, block: KVCacheBlock, *, cached: bool) -> bool:
        """Releases a live block; returns `True` if its buddy returned to `Mode.FREE`."""
        self.releases += 1
        place = block.block_id - self.base
        packed_from = self.packed_from
        if place < packed_from:
            if place < self.rem_start:
                u, idx = divmod(place - 1, self.unit_pages)
                klass = 0
            else:
                bit = 1 << (place - self.rem_start)
                self.rem_live &= ~bit
                self.rem_live_count -= 1
                if cached:
                    self.rem_cached |= bit
                return False
        else:
            u, idx = divmod(place - packed_from, self.unit_slots)
            klass = 1
        bit = 1 << idx
        b = self.buddies[u]
        was_full = (b.live | b.cached) == self.full_mask[klass]
        b.live &= ~bit
        self.live_slots[klass] -= 1
        if b.live == 0:
            self.live_buddies -= 1
            self.active_by_cls[klass] -= 1
        if cached:
            b.cached |= bit
            if b.live == 0:
                self.evictable[klass].append(u)
            return False
        if b.live == 0 and b.cached == 0:
            b.mode = Mode.FREE
            self.free_by_mode[b.last_mode.value].append(u)
            return True
        if b.live == 0 and b.cached != 0:
            self.evictable[klass].append(u)
        if was_full:
            self.partial[klass].append(u)
        return False

    def reset_cached(self) -> None:
        """Clears all cached-only slots when no physical pages are live."""
        assert self.used_physical_pages == 0
        for u, b in enumerate(self.buddies):
            if b.cached:
                b.cached = 0
                b.mode = Mode.FREE
                self.free_by_mode[b.last_mode.value].append(u)
        self.evictable[0].clear()
        self.evictable[1].clear()
        self.partial[0].clear()
        self.partial[1].clear()
        self.rem_cached = 0
        self.releases += 1


@final
class Chips:
    """Each chip's free blocks of each class: allocation takes free blocks of `owner` for `group`
    of the group's class, first those the group freed uncached, then those of the class no call
    wrote yet, then vLLM's queue of the class's cached ones in eviction order, then those another
    group of the class freed; a free or a touch moves a block on its own chip and class. A group
    short of its own blocks evicts a cached block before it takes another group's, so each group's
    freed blocks serve its next takes. A block taken holding another group's payload is stale until
    a step names it to zero."""

    def __init__(
        self, blocks: list[KVCacheBlock], chips: int, groups: int, classes: Classes | None = None
    ) -> None:
        # Each chip's run of blocks; the blocks past the last whole run belong to no chip.
        self.run = len(blocks) // chips
        self.classes = classes or Classes.one(self.run, groups)
        # The groups of each class.
        self.members = [
            [group for group, held in enumerate(self.classes.groups) if held == klass]
            for klass in range(len(self.classes.places))
        ]
        runs = [
            [
                blocks[chip * self.run + first : chip * self.run + end]
                for first, end in self.classes.places
            ]
            for chip in range(chips)
        ]
        for block in (block for run in runs for held in run for block in held):
            block.prev_free_block = block.next_free_block = None
        # Lists end with the block to take next. The engine's storage holds zeros until a call
        # writes it, so a block no group took holds no group's payload.
        self.unwritten = [[held[::-1] for held in run] for run in runs]
        self.freed: list[list[list[KVCacheBlock]]] = [[[] for _ in range(groups)] for _ in runs]
        self.queues = [[Queue([]) for _ in range(groups)] for _ in runs]
        self.evict_seq = [0] * len(blocks)
        self._seq = 0
        # Each chip's free blocks of each class, kept by every take and free.
        self.free = [[len(held) for held in run] for run in runs]
        # Each chip's free blocks of each class at the start, and those takes and touches removed.
        self.start = [list(held) for held in self.free]
        self.lost = [[0] * len(run) for run in runs]
        # Blocks no chip holds, which vLLM counts as free: the spares but the null block, and the
        # blocks past the runs.
        self.unqueued = len(blocks) - 1 - sum(len(held) for run in runs for held in run)
        # The group that took each block last, whose payload it holds where no zeros were written.
        self.groups: list[int | None] = [None] * len(blocks)
        self.stale: set[int] = set()
        self.owner: int | None = None
        self.group: int | None = None
        # Told the cached blocks each take evicts, their hashes still set; it may reorder the
        # queues, not allocate.
        self.evicted: Callable[[list[KVCacheBlock]], None] | None = None
        # Pool callback to clear prefix-cache metadata when an opposite-class buddy is reclaimed.
        self.evict_cached: Callable[[KVCacheBlock], object] | None = None
        self.dynamic: list[BuddyPool] | None = None
        if self.classes.units is not None and len(self.classes.places) == 2:
            unit_pages, unit_slots = self.classes.units
            packed_from = self.classes.places[1][0]
            self.dynamic = [
                BuddyPool(blocks, chip, self.run, packed_from, unit_pages, unit_slots)
                for chip in range(chips)
            ]

    def gained(self, chip: int) -> list[int]:
        """`chip`'s free blocks of each class that frees added."""
        held = zip(self.free[chip], self.start[chip], self.lost[chip], strict=True)
        return [free - start + lost for free, start, lost in held]

    def chip(self, block: KVCacheBlock) -> int:
        return block.block_id // self.run

    def klass(self, block: KVCacheBlock) -> int:
        """The class of `block`, of its place in its chip's run."""
        place = block.block_id % self.run
        return next(
            at for at, (first, end) in enumerate(self.classes.places) if first <= place < end
        )

    def available(self, chip: int, klass: int | None = None) -> int:
        """The free blocks of `chip`, of class `klass` or of every class."""
        if self.dynamic is not None:
            return self.dynamic[chip].available(klass)
        held = self.free[chip]
        return sum(held) if klass is None else held[klass]

    def fits_needs(self, chip: int, need: Sequence[int]) -> bool:
        """Whether `chip` can satisfy every class's block demand `need` simultaneously."""
        if self.dynamic is not None:
            return self.dynamic[chip].fits_needs(need[0], need[1])
        held = self.free[chip]
        for klass, count in enumerate(need):
            if count > held[klass]:
                return False
        return True

    def usage(self) -> float:
        """Fraction of physical HBM pages currently live across all chips."""
        if self.dynamic is None:
            return 0.0
        total = sum(pool.physical_pages for pool in self.dynamic)
        if not total:
            return 0.0
        return sum(pool.used_physical_pages for pool in self.dynamic) / total

    @property
    def num_free_blocks(self) -> int:
        """The owner's free blocks of the group's class, or of every class, or every chip's with
        the blocks no chip holds."""
        if self.owner is not None:
            klass = None if self.group is None else self.classes.groups[self.group]
            return self.available(self.owner, klass)
        if self.dynamic is not None:
            return sum(pool.available(None) for pool in self.dynamic)
        return sum(map(self.available, range(len(self.queues)))) + self.unqueued

    def _group_of(self, block: KVCacheBlock) -> int:
        group = self.groups[block.block_id]
        return self.members[self.klass(block)][0] if group is None else group

    def _pop_cached(self, owner: int, group: int, klass: int, limit: int) -> list[KVCacheBlock]:
        queues = self.queues[owner]
        same = queues[group]
        evicted = same.popleft_n(min(limit, same.num_free_blocks)) if same.num_free_blocks else []
        members = self.members[klass]
        if len(evicted) < limit and len(members) > 1:
            seq = self.evict_seq
            others = [queues[g] for g in members if g != group and queues[g].num_free_blocks]
            while len(evicted) < limit and others:
                best = min(
                    others,
                    key=lambda q: seq[
                        cast("KVCacheBlock", q.fake_free_list_head.next_free_block).block_id
                    ],
                )
                evicted.append(best.popleft())
                if not best.num_free_blocks:
                    others.remove(best)
        return evicted

    def _popleft_dynamic(self, count: int, owner: int, group: int) -> list[KVCacheBlock]:
        assert self.dynamic is not None
        pool = self.dynamic[owner]
        klass = self.classes.groups[group]
        freed = self.freed[owner]
        taken: list[KVCacheBlock] = []

        def take_from_freed(src_group: int) -> None:
            bucket = freed[src_group]
            while bucket and len(taken) < count:
                block = bucket.pop()
                accepted, needs_zero = pool.take_freed(block, klass)
                if not accepted:
                    continue
                if needs_zero or src_group != group:
                    self.stale.add(block.block_id)
                self.groups[block.block_id] = group
                taken.append(block)

        multi = len(self.members[klass]) > 1
        take_from_freed(group)
        while len(taken) < count:
            got = (
                pool.take_unused(klass, allow_flip=False, groups=self.groups, group=group)
                if multi
                else pool.take_unused(klass, allow_flip=False)
            )
            if got is None:
                break
            block, needs_zero = got
            if needs_zero or ((held := self.groups[block.block_id]) is not None and held != group):
                self.stale.add(block.block_id)
            self.groups[block.block_id] = group
            taken.append(block)

        if len(taken) < count:
            same = self.queues[owner][group]
            if same.num_free_blocks:
                evicted = same.popleft_n(min(count - len(taken), same.num_free_blocks))
                for block in evicted:
                    if pool.take_cached(block):
                        self.stale.add(block.block_id)
                    self.groups[block.block_id] = group
                taken.extend(evicted)
                if self.evicted is not None:
                    self.evicted(evicted)

        if multi:
            while len(taken) < count:
                got = pool.take_unused(klass, allow_flip=False)
                if got is None:
                    break
                block, needs_zero = got
                if needs_zero or (
                    (held := self.groups[block.block_id]) is not None and held != group
                ):
                    self.stale.add(block.block_id)
                self.groups[block.block_id] = group
                taken.append(block)

        if len(taken) < count and multi:
            evicted = self._pop_cached(owner, group, klass, count - len(taken))
            for block in evicted:
                needs_zero = pool.take_cached(block)
                if needs_zero or (
                    (held := self.groups[block.block_id]) is not None and held != group
                ):
                    self.stale.add(block.block_id)
                self.groups[block.block_id] = group
            taken.extend(evicted)
            if evicted and self.evicted is not None:
                self.evicted(evicted)

        while len(taken) < count:
            got = pool.take_unused(klass, allow_flip=True)
            if got is None:
                break
            block, needs_zero = got
            if needs_zero or ((held := self.groups[block.block_id]) is not None and held != group):
                self.stale.add(block.block_id)
            self.groups[block.block_id] = group
            taken.append(block)

        while len(taken) < count:
            reclaimed = pool.reclaim_buddy(klass, self.queues[owner], self.groups, self.members)
            if reclaimed is None:
                break
            block, needs_zero, evicted_other = reclaimed
            if evicted_other:
                if self.evicted is not None:
                    self.evicted(evicted_other)
                if self.evict_cached is not None:
                    for cb in evicted_other:
                        self.evict_cached(cb)
                else:
                    for cb in evicted_other:
                        cb.reset_hash()
            if needs_zero or ((held := self.groups[block.block_id]) is not None and held != group):
                self.stale.add(block.block_id)
            self.groups[block.block_id] = group
            taken.append(block)
            while len(taken) < count:
                got = pool.take_unused(klass, allow_flip=False)
                if got is None:
                    break
                b2, z2 = got
                if z2 or ((held := self.groups[b2.block_id]) is not None and held != group):
                    self.stale.add(b2.block_id)
                self.groups[b2.block_id] = group
                taken.append(b2)

        for other in self.members[klass]:
            if other != group and len(taken) < count:
                take_from_freed(other)

        self.lost[owner][klass] += len(taken)
        return taken

    def popleft_n(self, count: int) -> list[KVCacheBlock]:
        owner, group = self.owner, self.group
        if owner is None or group is None:
            raise RuntimeError(
                "a cache that keeps each block on one chip allocates to an owner's group"
            )
        if self.dynamic is not None:
            return self._popleft_dynamic(count, owner, group)
        klass, freed = self.classes.groups[group], self.freed[owner]
        if count == 1 and freed[group]:
            taken = [freed[group].pop()]
        else:
            taken = []

            def pop(blocks: list[KVCacheBlock]) -> None:
                if blocks and len(taken) < count:
                    keep = len(blocks) - min(count - len(taken), len(blocks))
                    taken.extend(reversed(blocks[keep:]))
                    del blocks[keep:]

            pop(freed[group])
            pop(self.unwritten[owner][klass])
            if len(taken) < count:
                evicted = self._pop_cached(owner, group, klass, count - len(taken))
                taken.extend(evicted)
                if evicted and self.evicted is not None:
                    self.evicted(evicted)
            for other in self.members[klass]:
                if other != group:
                    pop(freed[other])
        self.free[owner][klass] -= len(taken)
        self.lost[owner][klass] += len(taken)
        for block in taken:
            if (held := self.groups[block.block_id]) is not None and held != group:
                self.stale.add(block.block_id)
            self.groups[block.block_id] = group
        return taken

    def remove(self, block: KVCacheBlock) -> None:
        chip, klass = self.chip(block), self.klass(block)
        self.queues[chip][self._group_of(block)].remove(block)
        if self.dynamic is not None:
            self.dynamic[chip].take_cached(block)
        else:
            self.free[chip][klass] -= 1
        self.lost[chip][klass] += 1

    def demote(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Moves each free cached block of `blocks` to the front of its chip's eviction order of its
        class."""
        for block in blocks:
            if block.ref_cnt == 0 and block.block_hash is not None:
                queue = self.queues[self.chip(block)][self._group_of(block)]
                queue.remove(block)
                queue.appendleft(block)
                self._seq += 1
                self.evict_seq[block.block_id] = -self._seq

    def refresh(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Moves each free cached block of `blocks` to the back of its chip's eviction order of its
        class."""
        for block in blocks:
            if block.ref_cnt == 0 and block.block_hash is not None:
                queue = self.queues[self.chip(block)][self._group_of(block)]
                queue.remove(block)
                queue.append(block)
                self._seq += 1
                self.evict_seq[block.block_id] = self._seq

    def free_one(self, block: KVCacheBlock, *, cached: bool) -> None:
        """Returns one live block to its chip's cached queue or uncached group bucket."""
        bid, chip = block.block_id, block.block_id // self.run
        if not cached:
            if (group := self.groups[bid]) is None:
                raise RuntimeError(f"block {bid} was freed before a group took it")
            if self.dynamic is not None:
                self.dynamic[chip].release(block, cached=False)
                self.freed[chip][group].append(block)
            else:
                self.freed[chip][group].append(block)
                self.free[chip][self.classes.groups[group]] += 1
        else:
            group = self._group_of(block)
            self._seq += 1
            self.evict_seq[bid] = self._seq
            self.queues[chip][group].append(block)
            if self.dynamic is not None:
                self.dynamic[chip].release(block, cached=True)
            else:
                self.free[chip][self.classes.groups[group]] += 1

    def append_n(self, blocks: Iterable[KVCacheBlock]) -> None:
        for block in blocks:
            self.free_one(block, cached=True)

    def prepend_n(self, blocks: Iterable[KVCacheBlock]) -> None:
        for block in reversed(list(blocks)):
            group = self.groups[block.block_id]
            if group is None:
                raise RuntimeError(f"block {block.block_id} was freed before a group took it")
            chip = self.chip(block)
            if self.dynamic is not None:
                self.dynamic[chip].release(block, cached=False)
                self.freed[chip][group].append(block)
            else:
                self.freed[chip][group].append(block)
                self.free[chip][self.classes.groups[group]] += 1

    def zero(self, blocks: Iterable[int]) -> list[int]:
        """The stale blocks among `blocks`, the blocks a step takes anew, each once: the step zeroes
        them before its calls, so they hold no group's payload."""
        named = [block for block in dict.fromkeys(blocks) if block in self.stale]
        self.stale.difference_update(named)
        return named

    def by_chip(
        self, blocks: Iterable[KVCacheBlock]
    ) -> Iterator[tuple[tuple[int, int], list[KVCacheBlock]]]:
        """`blocks` by chip and class, each's in their order."""
        held: dict[tuple[int, int], list[KVCacheBlock]] = {}
        for block in blocks:
            held.setdefault((self.chip(block), self.klass(block)), []).append(block)
        return iter(held.items())


@dataclass(frozen=True, slots=True)
class Verdict:
    """`Manager.fits`'s answer for a waiting request on a chip, with the request's tokens, its
    `reserved` blocks and the chip's lost (a fit) or gained (a refusal) free blocks of each class
    then. A fit holds while each class loses at most its `slack`, and the chip with the reservation
    at most `total`; a refusal holds while a class short by its `slack` gains fewer, or the chip
    with the reservation fewer than `total`."""

    fits: bool
    shape: tuple[int, int, bool]
    reserved: int | None
    marks: tuple[int, ...]
    slack: tuple[int, ...]
    total: int | None
    # A whole-prompt check reserves its caller's live watermark and uses this prefill bound.
    prefill_end: int | None = None

    def holds(
        self, queue: Chips, chip: int, shape: tuple[int, int, bool], reserved: int | None
    ) -> bool:
        """Whether the answer stands for `shape` with `reserved` blocks."""
        if shape != self.shape or (reserved is None) != (self.reserved is None):
            return False
        change = 0 if reserved is None else reserved - cast("int", self.reserved)
        if queue.dynamic is not None:
            return not self.fits and change >= 0 and queue.dynamic[chip].releases == self.marks[0]
        moved = queue.lost[chip] if self.fits else queue.gained(chip)
        moves = [now - then for now, then in zip(moved, self.marks, strict=True)]
        if self.fits:
            return all(move <= slack for move, slack in zip(moves, self.slack, strict=True)) and (
                self.total is None or sum(moves) + change <= self.total
            )
        short = zip(moves, self.slack, strict=True)
        return any(slack > 0 and move < slack for move, slack in short) or (
            self.total is not None and sum(moves) - change < self.total
        )


@final
class Cached(BlockHashToBlockMap):
    """vLLM's cached blocks by hash, indexed per chip, and each request's searches of a chip,
    which hold until the chip's representative block of a hash a search read changes."""

    # A chip's blocks in a run of block ids.
    run: int  # pyright: ignore[reportUninitializedInstanceVariable]
    per_chip: list[dict[BlockHashWithGroupId, KVCacheBlock | dict[int, KVCacheBlock]]]  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each request's search of each chip: the request's tokens and hashes then, its result, and the
    # keys it read on the chip.
    found: dict[str, dict[int, tuple[tuple[int, int], Found, list[BlockHashWithGroupId]]]]  # pyright: ignore[reportUninitializedInstanceVariable]
    # The requests whose searches read each key on each chip.
    readers: dict[tuple[BlockHashWithGroupId, int], set[str]]  # pyright: ignore[reportUninitializedInstanceVariable]
    # The keys the search under way reads, `None` with none under way.
    read: list[BlockHashWithGroupId] | None  # pyright: ignore[reportUninitializedInstanceVariable]

    @classmethod
    def watch(cls, cached: BlockHashToBlockMap, run: int, chips: int = 0) -> Cached:
        """Turns `cached` into one that keeps per-chip index and searches."""
        cached.__class__ = cls
        watched = cast("Cached", cached)
        watched.run = run
        watched.per_chip = [{} for _ in range(chips)]
        watched.found = {}
        watched.readers = {}
        watched.read = None
        if watched._cache:  # pyright: ignore[reportPrivateUsage]
            pool_blocks = getattr(watched, "_blocks", None)
            dup_ids = getattr(watched, "_dup_ids", {})
            for key, entry in watched._cache.items():  # pyright: ignore[reportPrivateUsage]
                if isinstance(entry, int) and pool_blocks is not None:
                    ids = dup_ids.get(key)
                    if ids:
                        for bid in ids:
                            watched._index_add(key, pool_blocks[bid])
                    else:
                        watched._index_add(key, pool_blocks[entry])
                else:
                    items = entry.values() if isinstance(entry, dict) else (entry,)
                    for block in items:
                        watched._index_add(key, block)
        return watched

    @override
    def clear(self) -> None:
        super().clear()
        for chip_map in self.per_chip:
            chip_map.clear()
        self.found.clear()
        self.readers.clear()

    def _index_add(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> bool:
        chip = block.block_id // self.run
        per_chip = self.per_chip
        while chip >= len(per_chip):
            per_chip.append({})
        chip_map = per_chip[chip]
        held = chip_map.get(key)
        if held is None:
            chip_map[key] = block
            return True
        if isinstance(held, dict):
            held[block.block_id] = block
        elif held.block_id != block.block_id:
            chip_map[key] = {held.block_id: held, block.block_id: block}
        return False

    @override
    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        if self._index_add(key, block):
            self.drop_chip(key, block.block_id // self.run)
        super().insert(key, block)

    @override
    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        chip = block_id // self.run
        if chip < len(self.per_chip):
            chip_map = self.per_chip[chip]
            held = chip_map.get(key)
            if held is not None:
                if isinstance(held, dict):
                    first_id = next(iter(held))
                    if held.pop(block_id, None) is not None:
                        if block_id == first_id:
                            self.drop_chip(key, chip)
                        if not held:
                            del chip_map[key]
                        elif len(held) == 1:
                            chip_map[key] = next(iter(held.values()))
                elif held.block_id == block_id:
                    del chip_map[key]
                    self.drop_chip(key, chip)
        return super().pop(key, block_id)

    def drop(self, key: BlockHashWithGroupId, block_id: int) -> None:
        """Ends the searches that read `key` on the chip of block `block_id`."""
        self.drop_chip(key, block_id // self.run)

    def drop_chip(self, key: BlockHashWithGroupId, chip: int) -> None:
        """Ends the searches on `chip` that read `key`."""
        names = self.readers.pop((key, chip), None)
        if not names:
            return
        for name in names:
            self.forget_chip(name, chip)

    def keep(self, name: str, chip: int, shape: tuple[int, int], found: Found) -> None:
        """Keeps request `name`'s search of `chip`, which read the keys of `read`."""
        assert self.read is not None
        self.found.setdefault(name, {})[chip] = (shape, found, self.read)
        for key in self.read:
            self.readers.setdefault((key, chip), set()).add(name)

    def forget_chip(self, name: str, chip: int) -> None:
        """Drops request `name`'s search of `chip` alone."""
        by_chip = self.found.get(name)
        if by_chip is None or (entry := by_chip.pop(chip, None)) is None:
            return
        if not by_chip:
            del self.found[name]
        for key in entry[2]:
            if (bucket := self.readers.get((key, chip))) is not None:
                bucket.discard(name)
                if not bucket:
                    del self.readers[(key, chip)]

    def forget(self, name: str) -> None:
        """Drops request `name`'s searches."""
        for chip in tuple(self.found.get(name, ())):
            self.forget_chip(name, chip)


class Pool(BlockPool):
    """vLLM's block pool over `Chips`: a cached block counts only on the owner's chip."""

    free_block_queue: Chips  # pyright: ignore[reportIncompatibleVariableOverride]

    def take(self, count: int, group: int) -> list[KVCacheBlock]:
        """vLLM's `count` new blocks of the owner's chip for `group`, the blocks it freed first."""
        queue = self.free_block_queue
        queue.group = group
        try:
            return self.get_new_blocks(count)
        finally:
            queue.group = None

    def take_one(self, owner: int, group: int) -> KVCacheBlock:
        queue = self.free_block_queue
        if self.metrics_collector is None:
            klass = queue.classes.groups[group]
            bucket = queue.freed[owner][group]
            if queue.dynamic is not None:
                pool = queue.dynamic[owner]
                while bucket:
                    blk = bucket.pop()
                    accepted, needs_zero = pool.take_freed(blk, klass)
                    if not accepted:
                        continue
                    if needs_zero:
                        queue.stale.add(blk.block_id)
                    queue.groups[blk.block_id] = group
                    queue.lost[owner][klass] += 1
                    blk.ref_cnt += 1
                    return blk
                got = (
                    pool.take_unused(klass, allow_flip=False, groups=queue.groups, group=group)
                    if len(queue.members[klass]) > 1
                    else pool.take_unused(klass, allow_flip=False)
                )
                if got is not None:
                    blk, needs_zero = got
                    if needs_zero or (
                        (held := queue.groups[blk.block_id]) is not None and held != group
                    ):
                        queue.stale.add(blk.block_id)
                    queue.groups[blk.block_id] = group
                    queue.lost[owner][klass] += 1
                    blk.ref_cnt += 1
                    return blk
            elif bucket:
                blk = bucket.pop()
                queue.free[owner][klass] -= 1
                queue.lost[owner][klass] += 1
                queue.groups[blk.block_id] = group
                blk.ref_cnt += 1
                return blk
        prev_owner, prev_group = queue.owner, queue.group
        queue.owner, queue.group = owner, group
        try:
            return self.get_new_blocks(1)[0]
        finally:
            queue.owner, queue.group = prev_owner, prev_group

    @override
    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        if not evict_first and isinstance(ordered_blocks, list):
            n = len(ordered_blocks)
            weak_self = self._weak_self
            if n == 1:
                block = ordered_blocks[0]
                if block.is_null:
                    return
                if block.pool is None or block.pool is weak_self:
                    block.ref_cnt -= 1
                    if block.ref_cnt == 0:
                        queue = self.free_block_queue
                        if queue.dynamic is not None:
                            queue.free_one(
                                block, cached=block.block_hash is not None and self.enable_caching
                            )
                        else:
                            bid, chip = block.block_id, block.block_id // queue.run
                            if block.block_hash is None or not self.enable_caching:
                                if (group := queue.groups[bid]) is None:
                                    raise RuntimeError(
                                        f"block {bid} was freed before a group took it"
                                    )
                                queue.freed[chip][group].append(block)
                                queue.free[chip][queue.classes.groups[group]] += 1
                            else:
                                queue.free_one(block, cached=True)
                    return
            elif n > 1 and self.free_block_queue.dynamic is not None:
                queue = self.free_block_queue
                free_one = queue.free_one
                caching = self.enable_caching
                for block in ordered_blocks:
                    if block.is_null:
                        continue
                    if block.pool is not None and block.pool is not weak_self:
                        pool = block.pool()
                        if pool is not None:
                            pool.free_blocks([block])
                        continue
                    block.ref_cnt -= 1
                    if block.ref_cnt == 0:
                        free_one(block, cached=block.block_hash is not None and caching)
                return
        super().free_blocks(ordered_blocks, evict_first=evict_first)

    @override
    def get_usage(self) -> float:
        queue = self.free_block_queue
        if queue.dynamic is not None:
            return queue.usage()
        return super().get_usage()

    @override
    def reset_prefix_cache(self) -> bool:
        queue = self.free_block_queue
        if queue.dynamic is None:
            return super().reset_prefix_cache()
        used = sum(pool.used_physical_pages for pool in queue.dynamic)
        if used != 0:
            logger.warning(
                "Failed to reset prefix cache because some physical pages (%d) are still live",
                used,
            )
            return False
        self.cached_block_hash_to_block.clear()
        if hasattr(self, "cached_block_hashes_by_block"):
            self.cached_block_hashes_by_block.clear()
        for block in self.blocks:
            block.reset_hash()
        for chip, pool in enumerate(queue.dynamic):
            pool.reset_cached()
            for q in queue.queues[chip]:
                while q.num_free_blocks:
                    _ = q.popleft()
        if self.metrics_collector:
            self.metrics_collector.reset()
        if self.enable_kv_cache_events:
            from vllm.distributed.kv_events import AllBlocksCleared

            self.kv_event_queue.append(AllBlocksCleared())
        return True

    @override
    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        queue = self.free_block_queue
        if (owner := queue.owner) is None:
            raise RuntimeError(
                "a cache that keeps each block on one chip looks up an owner's blocks"
            )
        watched = self.cached_block_hash_to_block
        if not isinstance(watched, Cached):
            watched = Cached.watch(watched, queue.run, len(queue.queues))
        chip_map = watched.per_chip[owner] if owner < len(watched.per_chip) else None
        read = watched.read
        if len(kv_cache_group_ids) == 1:
            group = kv_cache_group_ids[0]
            key = (
                cast("BlockHashWithGroupId", block_hash + _GROUP_SUFFIX[group])
                if 0 <= group < len(_GROUP_SUFFIX)
                else make_block_hash_with_group_id(block_hash, group)
            )
            if read is not None:
                read.append(key)
            if chip_map is None or (held := chip_map.get(key)) is None:
                return None
            return [next(iter(held.values())) if isinstance(held, dict) else held]
        cached = []
        for group in kv_cache_group_ids:
            key = (
                cast("BlockHashWithGroupId", block_hash + _GROUP_SUFFIX[group])
                if 0 <= group < len(_GROUP_SUFFIX)
                else make_block_hash_with_group_id(block_hash, group)
            )
            if read is not None:
                read.append(key)
            if chip_map is None or (held := chip_map.get(key)) is None:
                return None
            cached.append(next(iter(held.values())) if isinstance(held, dict) else held)
        return cached


@final
class GroupPool:
    """The pool one vLLM group's manager allocates from: the group's new blocks come from
    `Pool.take`, everything else is the shared pool's."""

    def __init__(self, pool: Pool, group: int) -> None:
        self.pool = pool
        self.group = group
        self.free_blocks = pool.free_blocks
        self.null_block = pool.null_block
        self.get_cached_block = pool.get_cached_block
        self.cache_full_blocks = pool.cache_full_blocks
        self.touch = pool.touch
        self.hash_block_size = pool.hash_block_size
        self.num_gpu_blocks = pool.num_gpu_blocks
        self.free_block_queue = pool.free_block_queue

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        return self.pool.take(num_blocks, self.group)

    def __getattr__(self, name: str) -> object:
        return getattr(self.pool, name)


@dataclass(frozen=True, slots=True)
class Table:
    """A vLLM group's blocks of `block` tokens, of which a row reads the last `window` positions
    before it, or every one."""

    block: int
    window: int | None

    def reach(self, start: int, end: int) -> range:
        """The blocks that rows `start..end` read and write: from the first the first row's window
        reaches."""
        first = 0 if self.window is None else max(0, start - self.window) // self.block
        return range(first, -(-end // self.block))


# A request's mirrors: for each chip, empty on its owner's, a block for each index of each vLLM
# group's table, `None` where its chunks read nothing.
Lease = list[list[list[KVCacheBlock | None]]]


# The allocation methods of vLLM's managers whose stock form `Rule` reads.
STOCK: Final = ("get_num_blocks_to_allocate", "allocate_new_blocks", "remove_skipped_blocks")


@dataclass(frozen=True, slots=True)
class Rule:
    """How a vLLM group's manager allocates and frees a running request's blocks, as `Quiet` reads
    it: blocks of `block` tokens, and for a sliding window, its `window` and the tokens it retains
    past it, `retained`; a full group frees none."""

    block: int
    window: int | None = None
    retained: int = 0

    @classmethod
    def of(cls, single: SingleTypeKVCacheManager) -> Rule | None:
        """`single`'s rule, or `None` for a manager of an allocation or a window of its own."""
        kind = type(single)
        stock = (getattr(kind, name) is getattr(SingleTypeKVCacheManager, name) for name in STOCK)
        if isinstance(single, CrossAttentionManager) or not all(stock):
            return None
        frees = kind.get_num_skipped_tokens
        if frees is SingleTypeKVCacheManager.get_num_skipped_tokens:
            return cls(single.block_size)
        if frees is not SlidingWindowManager.get_num_skipped_tokens:
            return None
        params = cast("SlidingWindowManager.Params", single.manager_config.params)
        return cls(single.block_size, params.sliding_window, params.extra_retained_tokens)


@dataclass(slots=True)
class Quiet:
    """A running request's bounds within which vLLM's manager of each group allocates and frees
    none of its blocks: the token slots the group's blocks hold, and the processed tokens below
    which the group's window passes no block it holds; with the group's first block it holds and
    the least of each bound."""

    slots: list[int]
    processed: list[int | float]
    held: list[int]
    least: int
    first: int | float

    @classmethod
    def of(
        cls,
        groups: Sequence[tuple[SingleTypeKVCacheManager, Rule]],
        request: str,
        before: Quiet | None,
        changed: Iterable[int] | None = None,
    ) -> Quiet | None:
        """The bounds of `request`'s blocks in each group's manager under its rule, or `None` while
        a group holds none; `before`, the request's bounds of an earlier step, names the blocks it
        held then, before which every block is still null. With `changed`, the groups whose blocks
        changed since `before`, every other group keeps its bounds there."""
        inf = float("inf")
        reuse = before is not None and changed is not None
        if reuse:
            slots, processed, held = before.slots, before.processed, before.held
        else:
            n = len(groups)
            if not n:
                return None
            slots, processed, held = [0] * n, [0.0] * n, [0] * n
            changed = range(n)
        for at in changed:
            single, rule = groups[at]
            if (blocks := single.req_to_blocks.get(request)) is None:
                return None
            n_blk = len(blocks)
            slots[at] = n_blk * rule.block
            first = held[at] if reuse else (before.held[at] if before is not None else 0)
            bound: int | float = inf
            if rule.window is not None:
                null = single._null_block  # pyright: ignore[reportPrivateUsage]
                while first < n_blk and blocks[first] is null:
                    first += 1
                if first < n_blk:
                    bound = (first + 1) * rule.block + rule.window - 1 + rule.retained
            processed[at], held[at] = bound, first
        if reuse:
            before.least, before.first = min(slots), min(processed)
            return before
        return cls(slots, processed, held, min(slots), min(processed))


@final
class Empty(KVCacheBlocks):
    """vLLM's shared empty allocation, whose block IDs a step reads for each running request that
    takes no new block."""

    @override
    def get_block_ids(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, allow_none: bool = False, *, group_ids: Sequence[int] | None = None
    ) -> tuple[list[int], ...] | None:
        if allow_none:
            return None
        return super().get_block_ids(group_ids=group_ids)


@final
class Owner:
    """The chip whose blocks a cache's free queue allocates and frees within a `with` block."""

    __slots__ = ("chip", "queue")

    def __init__(self, queue: Chips, chip: int | None) -> None:
        self.queue = queue
        self.chip = chip

    def __enter__(self) -> None:
        self.queue.owner = self.chip

    def __exit__(self, *_: object) -> None:
        self.queue.owner = None


class Manager(KVCacheManager):
    """vLLM's cache manager allocating each request's blocks on its owner's chip, and the mirrors
    of a request whose rows a step runs on the other chips."""

    block_pool: Pool  # pyright: ignore[reportIncompatibleVariableOverride]
    owners: dict[str, int]
    leases: dict[str, Lease]  # pyright: ignore[reportUninitializedInstanceVariable]
    # The blocks leased as mirrors since the last step's output took them.
    leased: list[int]  # pyright: ignore[reportUninitializedInstanceVariable]
    tables: list[Table]  # pyright: ignore[reportUninitializedInstanceVariable]
    shared: int  # pyright: ignore[reportUninitializedInstanceVariable]
    # The blocks of each class each request keeps free on its chip.
    reserve: list[int]  # pyright: ignore[reportUninitializedInstanceVariable]
    resumed: int | None  # pyright: ignore[reportUninitializedInstanceVariable]
    parts: bool  # pyright: ignore[reportUninitializedInstanceVariable]
    eviction: Literal["lru", "resume"]  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each owned request, whose `load` is the rows its chip runs for it.
    held: dict[str, Request]  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each chip's owned requests.
    requests: list[int]  # pyright: ignore[reportUninitializedInstanceVariable]
    # The most rows a request's `load` counts, its rows a step; none counts its uncomputed tokens.
    step: int | None  # pyright: ignore[reportUninitializedInstanceVariable]
    # The chips the scheduler found full this step, set by it each step, which a new request takes
    # only when no other chip admits it.
    closed: set[int]  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each chip's prompt rows this step, set by the scheduler each step, which a chip's prompts'
    # loads count together at most; none counts every prompt's load.
    budgets: list[int]  # pyright: ignore[reportUninitializedInstanceVariable]
    # A chip that admits no new request while the scheduler sets it, for a request it moves off the
    # chip that holds its prefix.
    barred: int | None  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each chip's loads of one row and its prompts' loads of more, as `tally` took them in the
    # step, and each request's load there; `None` until a step places a request.
    rows: list[int] | None  # pyright: ignore[reportUninitializedInstanceVariable]
    prompts: list[int] | None  # pyright: ignore[reportUninitializedInstanceVariable]
    taken: dict[str, int]  # pyright: ignore[reportUninitializedInstanceVariable]
    # The owned requests whose `load` a step may have changed since `tally` took them.
    stale: set[str]  # pyright: ignore[reportUninitializedInstanceVariable]
    # The last placement's request, its chip and that chip's cached prefix.
    searched: tuple[str, int, tuple[KVCacheBlocks, int, int]] | None  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each waiting request's least new blocks of each group on each chip past a cached prefix, and
    # the chip's last answer.
    floors: dict[str, dict[int, tuple[Found, list[int], Verdict | None]]]  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each request's tokens its pending steps leave cached once they end, oldest first.
    frontiers: dict[str, deque[int]]  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each running request's bounds of a step that changes none of its blocks, and each group's
    # manager with its rule; no bounds when a manager follows a rule of its own.
    quiet: dict[str, Quiet]  # pyright: ignore[reportUninitializedInstanceVariable]
    rules: list[tuple[SingleTypeKVCacheManager, Rule]] | None  # pyright: ignore[reportUninitializedInstanceVariable]
    _fast_sw: tuple[Any, ...] | None  # pyright: ignore[reportUninitializedInstanceVariable]
    # The most tokens a call cached each request's blocks through.
    cached: dict[str, int]  # pyright: ignore[reportUninitializedInstanceVariable]
    # The tokens vLLM's coordinator rounds a call's tokens down to, a multiple of this, and the
    # most rounded tokens a call of vLLM's caching took for each request; `None` when vLLM's
    # coordinator rounds no call alike.
    rounding: int | None  # pyright: ignore[reportUninitializedInstanceVariable]
    rounded: dict[str, int]  # pyright: ignore[reportUninitializedInstanceVariable]
    # Where each request keeps the windows' tails for its session's next prompt.
    exits: window.Exits  # pyright: ignore[reportUninitializedInstanceVariable]
    # vLLM's in-flight prefills and its count of a prefill's remaining blocks, which an async load
    # keeps free; none until a scheduler sets them.
    prefills: set[Request]  # pyright: ignore[reportUninitializedInstanceVariable]
    remaining: Callable[[Request], int] | None  # pyright: ignore[reportUninitializedInstanceVariable]
    # The in-flight prefills `reserved` counted and its split of their remaining blocks.
    reserves: tuple[int, list[int]] | None  # pyright: ignore[reportUninitializedInstanceVariable]
    # Each in-flight prefill's remaining blocks, by the tokens it had computed and held then.
    remains: dict[str, tuple[tuple[int, int], int]]  # pyright: ignore[reportUninitializedInstanceVariable]

    @classmethod
    def install(
        cls,
        manager: KVCacheManager,
        config: KVCacheConfig,
        chips: int,
        shared: int,
        reserve: int | list[int] = 0,
        resumed: int | None = None,
        parts: bool = True,
        eviction: Literal["lru", "resume"] = "lru",
        *,
        classes: Classes | None = None,
        step: int | None = None,
    ) -> None:
        """Turns `manager` of `config`, before it allocates a block, into one of `chips` chips'
        owners, a step running more than `shared` rows of a request on every chip, each request
        keeping `reserve` blocks free on its chip (of each class, or of the first), its blocks in
        `classes` (one when `None`). A request resuming a cached prefix runs on every chip too
        while at least `resumed` of its prompt rows are left. A chip evicts its cached blocks in
        the `eviction` order (`Section.eviction`). A request counts at most `step` rows toward its
        chip's load (`Section.owner_rows`)."""
        pool = manager.block_pool
        groups = len(config.kv_cache_groups)
        queue = Chips(pool.blocks, chips, groups, classes)
        pool.free_block_queue = queue  # pyright: ignore[reportAttributeAccessIssue]
        pool.__class__ = Pool
        queue.evict_cached = getattr(pool, "_maybe_evict_cached_block", None)
        _ = Cached.watch(pool.cached_block_hash_to_block, queue.run, chips)
        for group, single in enumerate(manager.coordinator.single_type_managers):
            single.block_pool = GroupPool(cast("Pool", pool), group)  # pyright: ignore[reportAttributeAccessIssue]
        manager.__class__ = cls
        manager.empty_kv_cache_blocks = Empty(manager.empty_kv_cache_blocks.blocks)
        installed = cast("Manager", manager)
        if len(queue.classes.places) > 1:
            # vLLM counts a request's blocks of every group against one pool's free blocks.
            manager.coordinator.get_num_blocks_to_allocate = installed.need  # pyright: ignore[reportAttributeAccessIssue]
        installed.owners = {}
        installed.leases = {}
        installed.leased = []
        installed.tables = [
            Table(
                group.block_size,
                group.manager_config.params.sliding_window
                if isinstance(group.manager_config.params, SlidingWindowManager.Params)
                else None,
            )
            for group in config.kv_cache_groups
        ]
        installed.shared = shared
        held = [reserve] if isinstance(reserve, int) else list(reserve)
        installed.reserve = held + [0] * (len(queue.classes.places) - len(held))
        installed.resumed = resumed
        installed.parts = parts
        installed.eviction = eviction
        installed.held = {}
        installed.requests = [0] * chips
        installed.step = step
        installed.closed = set()
        installed.budgets = []
        installed.barred = None
        installed.rows = None
        installed.prompts = None
        installed.taken = {}
        installed.stale = set()
        installed.non_unit = set()
        installed.searched = None
        installed.floors = {}
        installed.frontiers = defaultdict(deque)
        installed.quiet = {}
        installed.cached = {}
        installed.prefills = set()
        installed.remaining = None
        installed.reserves = None
        installed.remains = {}
        coordinator = manager.coordinator
        # vLLM's hybrid coordinator caches every group through the call's tokens rounded down to
        # its block, unless a group drafts or hits land within a block.
        installed.rounding = (
            coordinator.scheduler_block_size
            if type(coordinator).cache_blocks is HybridKVCacheCoordinator.cache_blocks
            and type(coordinator).get_num_cacheable_tokens
            is HybridKVCacheCoordinator.get_num_cacheable_tokens
            and not coordinator.enable_partial_hash_hits
            and coordinator.block_pool.num_hash_lookahead_tokens == 0
            else None
        )
        installed.rounded = {}
        installed.exits = window.Exits(
            coordinator.scheduler_block_size,
            getattr(coordinator, "hash_block_size", coordinator.scheduler_block_size),
        )
        for single in coordinator.single_type_managers:
            if isinstance(single, window.Manager):
                single.exits = installed.exits
        rules = [Rule.of(single) for single in manager.coordinator.single_type_managers]
        installed.rules = (
            None
            if any(rule is None for rule in rules)
            else list(
                zip(
                    manager.coordinator.single_type_managers, cast("list[Rule]", rules), strict=True
                )
            )
        )
        sw_candidates = (
            [
                (rule.block, g)
                for g, (_, rule) in enumerate(installed.rules)
                if rule.window is not None
            ]
            if installed.rules is not None
            else []
        )
        if sw_candidates:
            assert installed.rules is not None
            _, fast_g = min(sw_candidates)
            fast_single, fast_rule = installed.rules[fast_g]
            assert fast_rule.window is not None
            f_cls = installed.block_pool.free_block_queue.classes.groups[fast_g]
            f_need_cls = [0] * len(installed.block_pool.free_block_queue.classes.places)
            f_need_cls[f_cls] = 1
            installed._fast_sw = (
                fast_g,
                fast_single,
                fast_rule.block,
                fast_rule.window - 1 + fast_rule.retained,
                fast_single._null_block,  # pyright: ignore[reportPrivateUsage]
                fast_single.req_to_blocks,
                f_cls,
                f_need_cls,
                tuple(g for g in range(len(installed.rules)) if g != fast_g),
            )
        else:
            installed._fast_sw = None

    def on(self, owner: int | None) -> Owner:
        return Owner(self.block_pool.free_block_queue, owner)

    def owner(self, request: Request) -> int:
        """The request's chip, chosen once a chip admits it, as the module says; a chip none of
        whose blocks admit it still names the best one, which refuses its allocation."""
        known = self.owners.get(request.request_id)
        if known is not None:
            return known
        queue = self.block_pool.free_block_queue
        chips = len(queue.queues)
        rows = self.tally()
        found = self.searches(request)
        hits = [result[1] for result in found]
        loads = [self.load(request, hit) for hit in hits]
        admits = [chip != self.barred and self.admits(chip) for chip in range(chips)]
        zero_hit, shared_counts, fit = not any(hits), None, []
        shape = (request.num_tokens, request.num_computed_tokens, True)
        for chip in range(chips):
            if zero_hit and shared_counts is None:
                floor = self.floors.get(request.request_id, {}).get(chip)
                if not (
                    floor is not None
                    and floor[0] is found[chip]
                    and (
                        self.short(chip, floor[1])
                        or (
                            floor[2] is not None
                            and floor[2].prefill_end is None
                            and floor[2].holds(queue, chip, shape, None)
                        )
                    )
                ):
                    shared_counts = self._prompt_counts(request, 0, found[0])
            fit.append(self.fits(request, chip, found[chip], precomputed=shared_counts))
        # Closed chips steer hitless requests, and budgeted decode where Budget enforces patience.
        cached = any(hits) and self.barred is None and not self.budgets
        opened = [admits[chip] and (cached or chip not in self.closed) for chip in range(chips)]
        if not any(opened):
            opened = admits
        if not cached and local_prefill(request):
            busy = {self.owners[name] for name, other in self.held.items() if local_prefill(other)}
            available = [room and fit[c] and c not in busy for c, room in enumerate(opened)]
            if any(available):
                opened = available

        if self.budgets:
            dec_rows = cast("list[int]", self.rows)
            prm_rows = cast("list[int]", self.prompts)
            if all(ld <= 1 for ld in loads):
                base = dec_rows
                after = [dec_rows[c] + loads[c] for c in range(chips)]
            else:
                base = [dec_rows[c] + prm_rows[c] for c in range(chips)]
                after = [base[c] + loads[c] for c in range(chips)]
            prompt_tie = prm_rows
        else:
            base = rows
            after = [self.runs(chip, loads[chip]) for chip in range(chips)]
            prompt_tie = [0] * chips

        def busiest(chip: int) -> int:
            return max(after[at] if at == chip else base[at] for at in range(chips))

        def over(chip: int) -> bool:
            return self.step is not None and after[chip] > self.step

        def tile(chip: int) -> int:
            return (after[chip] + TILE - 1) // TILE

        dynamic = getattr(queue, "dynamic", None)
        start = getattr(queue, "start", None)
        low_kv = (
            any(pool.available(0) * 100 < pool.physical_pages * 15 for pool in dynamic)
            if dynamic is not None
            else (
                any(queue.available(c) * 100 < sum(start[c]) * 15 for c in range(chips))
                if start is not None
                else False
            )
        )
        if self.budgets and all(ld <= 1 for ld in loads) and low_kv:
            chosen = min(
                range(chips),
                key=lambda chip: (
                    not admits[chip],
                    not fit[chip],
                    not opened[chip],
                    over(chip),
                    tile(chip),
                    -queue.available(chip),
                    busiest(chip),
                    after[chip],
                    prompt_tie[chip],
                    -hits[chip],
                ),
            )
        else:
            chosen = min(
                range(chips),
                key=lambda chip: (
                    not admits[chip],
                    not fit[chip],
                    not opened[chip],
                    busiest(chip),
                    over(chip),
                    after[chip],
                    prompt_tie[chip],
                    -hits[chip],
                    -queue.available(chip),
                ),
            )
        if self.step is not None:
            holder = max(
                range(chips),
                key=lambda chip: (
                    opened[chip],
                    hits[chip],
                    -tile(chip),
                    -busiest(chip),
                    -after[chip],
                ),
            )
            band = min(BAND, self.budgets[holder]) if self.budgets else BAND
            if (
                opened[holder]
                and fit[holder] >= fit[chosen]
                and hits[holder] > hits[chosen]
                and (not self.budgets or self.budgets[holder] > 0)
                and after[holder] <= after[chosen] + band
                and tile(holder) <= tile(chosen)
            ):
                chosen = holder
        if admits[chosen]:
            name = request.request_id
            self.owners[name] = chosen
            self.held[name] = request
            self.requests[chosen] += 1
            self.weigh(name, chosen, self.load(request))
            self.stale.add(name)
        self.searched = (request.request_id, chosen, found[chosen])
        return chosen

    def searches(self, request: Request) -> list[tuple[KVCacheBlocks, int, int]]:
        """Each chip's cached prefix of `request`: its blocks, its tokens and its junction."""
        return [self.search(request, chip) for chip in range(len(self.requests))]

    def search(self, request: Request, chip: int) -> Found:
        """`chip`'s cached prefix of `request`: its blocks, its tokens and its junction. A search
        holds while the request's tokens and the chip's blocks of each hash it read stay."""
        cached = self.block_pool.cached_block_hash_to_block
        if not isinstance(cached, Cached):
            # vLLM's prefix cache reset replaces the map.
            queue = self.block_pool.free_block_queue
            cached = Cached.watch(cached, queue.run, len(queue.queues))
        name = request.request_id
        shape = (request.num_tokens, len(request.block_hashes))
        known = cached.found.get(name, {}).get(chip)
        if known is not None and known[0] == shape:
            return known[1]
        cached.read = []
        try:
            with self.on(chip):
                found = super().get_computed_blocks(request)
            cached.keep(name, chip, shape, found)
        finally:
            cached.read = None
        return found

    def _prompt_reach(self, request: Request, tokens: int, end: int) -> int:
        if handed(request):
            return end
        step = self.load(request, tokens)
        if self.step is None and self.budgets:
            step = min(step, max(self.coordinator.scheduler_block_size, max(self.budgets)))
        return min(end, tokens + step)

    def _prompt_counts(self, request: Request, chip: int, found: Found) -> list[int]:
        blocks, tokens, _ = found
        end = max(request.num_tokens, tokens + 1)
        granule = self.coordinator.scheduler_block_size
        computed = max(tokens, (end - 1) // granule * granule) if handed(request) else tokens
        reach = self._prompt_reach(request, tokens, end)
        with self.on(chip):
            whole = self.counts(request.request_id, end, blocks.blocks, 0, computed, tokens, end)
            step = (
                whole
                if reach == end
                else self.counts(
                    request.request_id, reach, blocks.blocks, 0, computed, tokens, reach
                )
            )
        return [
            part if single.get_num_skipped_tokens(end) else full
            for full, part, single in zip(
                whole, step, self.coordinator.single_type_managers, strict=True
            )
        ]

    def refused_all(
        self, request: Request, closed: set[int], *, spec_blocks: int = 0, watermark: int = 0
    ) -> bool:
        name = request.request_id
        by_chip = self.floors.get(name)
        cached = self.block_pool.cached_block_hash_to_block
        if (
            not by_chip
            or not isinstance(cached, Cached)
            or not (found_map := cached.found.get(name))
        ):
            return False
        queue = self.block_pool.free_block_queue
        search_shape = (request.num_tokens, len(request.block_hashes))
        fit_shape = (request.num_tokens, request.num_computed_tokens, True)
        for chip in range(len(queue.queues)):
            if chip in closed:
                continue
            entry, floor = found_map.get(chip), by_chip.get(chip)
            if (
                entry is None
                or entry[0] != search_shape
                or floor is None
                or floor[0] is not entry[1]
            ):
                return False
            if self.short(chip, floor[1]):
                continue
            prior = floor[2]
            if prior is None or prior.fits or prior.prefill_end is not None:
                return False
            reserved = (
                None if prior.reserved is None else self.reservation(chip) + spec_blocks + watermark
            )
            if not prior.holds(queue, chip, fit_shape, reserved):
                return False
        return True

    def fits(
        self,
        request: Request,
        chip: int,
        found: Found,
        reserved: int | None = None,
        sequence: Callable[[], int | None] | None = None,
        *,
        precomputed: list[int] | None = None,
    ) -> bool:
        """Whether `chip` holds the blocks of each class that `request`'s prompt past `found`, its
        cached prefix there, takes; with `reserved`, those blocks with `reserved` more free, as
        vLLM admits an async load; with `sequence`, the whole prompt's blocks under vLLM's admission
        cap with the blocks `sequence` gives more free, unless it gives none, as vLLM's
        full-sequence check takes them. A chip short of a class's blocks without the blocks of
        `found` refuses before they are counted again, and the last answer of `found` stands
        while the chip's free blocks keep it (`Verdict`)."""
        name = request.request_id
        queue = self.block_pool.free_block_queue
        shape = (request.num_tokens, request.num_computed_tokens, sequence is None)
        floor = self.floors.get(name, {}).get(chip)
        if floor is not None and floor[0] is found:
            if self.short(chip, floor[1]):
                return False
            prior = floor[2]
            if prior is not None:
                if prior.prefill_end is None:
                    if prior.holds(queue, chip, shape, reserved):
                        return prior.fits
                elif sequence is not None and reserved is None:
                    prefill = max(request.num_prompt_tokens, request.num_tokens - 1)
                    if prefill == prior.prefill_end and prior.holds(queue, chip, shape, sequence()):
                        return prior.fits
        blocks, tokens, _ = found
        end = max(request.num_tokens, tokens + 1)
        # The connector loads a handed prompt to its last scheduler block, which the windowed
        # groups skip as computed; a prompt this server computes runs at most its load a step, and
        # a windowed group frees the blocks its window passed each step.
        granule = self.coordinator.scheduler_block_size
        loaded = (end - 1) // granule * granule
        computed = max(tokens, loaded) if handed(request) else tokens
        reach = end if handed(request) else min(end, tokens + self.load(request, tokens))
        counts = (
            precomputed if precomputed is not None else self._prompt_counts(request, chip, found)
        )
        # Each group's new blocks: its count, less the free blocks of `found` it counts as taken.
        null = self.block_pool.null_block
        unretained = self.coordinator.retention_interval == 0
        floors: list[int] = []
        for count, group, single in zip(
            counts, blocks.blocks, self.coordinator.single_type_managers, strict=True
        ):
            if (
                unretained
                and isinstance(single, SlidingWindowManager)
                and group
                and group[0] is null
            ):
                # Sliding-window hits populate only a contiguous tail; stop at the first null block.
                free_cached = 0
                for idx in range(len(group) - 1, -1, -1):
                    blk = group[idx]
                    if blk is null:
                        break
                    if blk.ref_cnt == 0:
                        free_cached += 1
                floors.append(count - free_cached)
            else:
                floors.append(count - sum(blk.ref_cnt == 0 for blk in group if blk is not null))
        taken = sum(counts)
        free = queue.available(chip)
        need = [0] * len(queue.classes.places)
        for group, count in enumerate(counts):
            need[queue.classes.groups[group]] += count
        left = [queue.available(chip, klass) - count for klass, count in enumerate(need)]
        pooled = taken <= self.block_pool.num_gpu_blocks
        verdict = None
        is_dynamic = queue.dynamic is not None
        if is_dynamic:
            assert queue.dynamic is not None
            pool = queue.dynamic[chip]
            phys_need = need[0] + (
                (need[1] * pool.unit_pages + pool.unit_slots - 1) // pool.unit_slots
                if len(need) > 1
                else 0
            )
            spare = None if reserved is None else free - phys_need - reserved
            refused = not pool.fits_needs(
                need[0] + (reserved or 0), need[1] if len(need) > 1 else 0
            ) or (spare is not None and spare < 0)
        else:
            spare = None if reserved is None else free - taken - reserved
            refused = not queue.fits_needs(chip, need) or (spare is not None and spare < 0)
        if refused or not pooled:
            if refused and pooled:
                if is_dynamic:
                    assert queue.dynamic is not None
                    verdict = Verdict(
                        False, shape, reserved, (queue.dynamic[chip].releases,), (), None
                    )
                else:
                    over = None if spare is None or spare >= 0 else -spare
                    short = tuple(-room for room in left)
                    verdict = Verdict(
                        False, shape, reserved, tuple(queue.gained(chip)), short, over
                    )
            self.floors.setdefault(name, {})[chip] = (found, floors, verdict)
            return False
        headroom = None if sequence is None or reach == end else sequence()
        # A fit holds while no block of `found` can push the count past the pool.
        bounded = taken + sum(map(len, blocks.blocks)) <= self.block_pool.num_gpu_blocks
        if headroom is None and bounded and not is_dynamic and (sequence is None or reach == end):
            verdict = Verdict(True, shape, reserved, tuple(queue.lost[chip]), tuple(left), spare)
        self.floors.setdefault(name, {})[chip] = (found, floors, verdict)
        if headroom is None:
            return True
        prefill = max(request.num_prompt_tokens, request.num_tokens - 1)
        with self.on(chip):
            capped = self.counts(name, end, blocks.blocks, 0, computed, tokens, end, True, prefill)
        if reserved is not None:
            if is_dynamic:
                assert queue.dynamic is not None
                by_class = [0] * len(left)
                for group, count in enumerate(capped):
                    by_class[queue.classes.groups[group]] += count
                pool = queue.dynamic[chip]
                return pool.fits_needs(
                    by_class[0] + headroom, by_class[1] if len(by_class) > 1 else 0
                )
            return not self.short(chip, capped) and sum(capped) + headroom <= free
        by_class = [0] * len(left)
        for group, count in enumerate(capped):
            by_class[queue.classes.groups[group]] += count
        cap_left = [queue.available(chip, klass) - count for klass, count in enumerate(by_class)]
        if is_dynamic:
            assert queue.dynamic is not None
            pool = queue.dynamic[chip]
            phys_cap = by_class[0] + (
                (by_class[1] * pool.unit_pages + pool.unit_slots - 1) // pool.unit_slots
                if len(by_class) > 1
                else 0
            )
            spare = free - phys_cap - headroom
            fits = spare >= 0 and pool.fits_needs(
                by_class[0] + headroom, by_class[1] if len(by_class) > 1 else 0
            )
        else:
            spare = free - sum(capped) - headroom
            fits = spare >= 0 and queue.fits_needs(chip, by_class)
        if fits and bounded and not is_dynamic:
            # Both the next step and the whole prompt must still fit in each class.
            slack = tuple(min(a, b) for a, b in zip(left, cap_left, strict=True))
            verdict = Verdict(True, shape, headroom, tuple(queue.lost[chip]), slack, spare, prefill)
        elif not fits:
            if is_dynamic:
                assert queue.dynamic is not None
                verdict = Verdict(
                    False, shape, headroom, (queue.dynamic[chip].releases,), (), None, prefill
                )
            else:
                # A short whole prompt still refuses even if the next step's fit changes.
                short = tuple(-room for room in cap_left)
                over = -spare if spare < 0 else None
                verdict = Verdict(
                    False, shape, headroom, tuple(queue.gained(chip)), short, over, prefill
                )
        self.floors[name][chip] = (found, floors, verdict)
        return fits

    def hits(self, request: Request) -> list[int]:
        """Each chip's cached prefix tokens of `request`."""
        return [result[1] for result in self.searches(request)]

    def admits(self, chip: int) -> bool:
        """Whether `chip`'s free blocks keep each class's reserve for its requests and one more."""
        queue = self.block_pool.free_block_queue
        if queue.dynamic is not None:
            return queue.fits_needs(
                chip, [reserve * (self.requests[chip] + 1) for reserve in self.reserve]
            )
        return all(
            queue.available(chip, klass) >= reserve * (self.requests[chip] + 1)
            for klass, reserve in enumerate(self.reserve)
        )

    def load(self, request: Request, computed: int | None = None) -> int:
        """The rows `request` adds to its chip's load: one for a prompt the prefill server completed
        for this server to load, else its tokens past `computed` (its computed tokens by default),
        at most `step`."""
        done = request.num_computed_tokens if computed is None else computed
        if done < request.num_prompt_tokens and handed(request):
            return 1
        left = request.num_tokens - done
        if left <= 0 and request.status is RequestStatus.RUNNING:
            left = 1
        return left if self.step is None else min(left, self.step)

    def tally(self) -> list[int]:
        """Each chip's rows its owned requests still run a step (`runs`): one scan a step, then
        each request a step allocated or cached for read again."""
        chips, held, step_cap = len(self.requests), self.held, self.step
        running_st, waiting_st = RequestStatus.RUNNING, RequestStatus.WAITING
        non_unit = self.non_unit
        if self.rows is None:
            rows, prompts, taken = [0] * chips, [0] * chips, {}
            non_unit.clear()
            items: Iterable[tuple[str, int]] = self.owners.items()
            subtract = False
        else:
            rows, prompts, taken = self.rows, cast("list[int]", self.prompts), self.taken
            owners = self.owners
            items = [(n, owners[n]) for n in self.stale if n in owners]
            subtract = True
        for name, chip in items:
            if subtract:
                before = taken.pop(name, 0)
                if before > 1:
                    prompts[chip] -= before
                else:
                    rows[chip] -= before
            req = held[name]
            done = req.num_computed_tokens
            if req.status is waiting_st and done == 0:
                ld = 0
                non_unit.add(name)
            elif done < req.num_prompt_tokens and handed(req):
                ld = 1
                non_unit.add(name)
            else:
                n_all = len(req._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                ld = n_all - done
                if ld <= 0 and req.status is running_st:
                    ld = 1
                elif step_cap is not None and ld > step_cap:
                    ld = step_cap
                if (
                    ld == 1
                    and req.status is running_st
                    and done >= req.num_prompt_tokens
                    and done >= n_all - 1
                ):
                    non_unit.discard(name)
                else:
                    non_unit.add(name)
            taken[name] = ld
            if ld > 1:
                prompts[chip] += ld
            else:
                rows[chip] += ld
        self.rows, self.prompts, self.taken = rows, prompts, taken
        self.stale.clear()
        return [self.runs(chip) for chip in range(chips)]

    def weigh(self, request: str, chip: int, load: int | None) -> None:
        """Counts `load` rows of `request` on `chip` in place of the rows it counted there, none for
        a request that leaves the chip."""
        rows, prompts = cast("list[int]", self.rows), cast("list[int]", self.prompts)
        before = self.taken.pop(request, 0)
        if before > 1:
            prompts[chip] -= before
        else:
            rows[chip] -= before
        if load is None:
            self.non_unit.discard(request)
            return
        self.taken[request] = load
        self.non_unit.add(request)
        if load > 1:
            prompts[chip] += load
        else:
            rows[chip] += load

    def runs(self, chip: int, load: int = 0) -> int:
        """The rows `chip` runs a step for its owned requests and one more of `load` rows: its
        prompts' loads together at most its budget while the server sets a step's rows."""
        rows, prompts = cast("list[int]", self.rows)[chip], cast("list[int]", self.prompts)[chip]
        if load > 1:
            prompts += load
        else:
            rows += load
        if self.budgets and self.step is not None:
            prompts = min(prompts, self.budgets[chip])
        return rows + prompts

    def changed(self, request: str) -> None:
        """`request`'s tokens or the cache may change: `tally` reads it again, and no placement's
        prefix search holds."""
        if self.rows is not None:
            self.stale.add(request)
        self.searched = None

    def settle(self) -> None:
        """Ends the step's `tally` and `reserved`: tokens change between steps."""
        self.searched, self.reserves = None, None
        if self.rows is not None and len(self.taken) == len(self.owners):
            self.stale.update(self.non_unit)
            return
        self.rows, self.prompts = None, None
        self.taken = {}
        self.stale.clear()
        self.non_unit.clear()

    def reserved(self) -> list[int]:
        """Each chip's blocks that the in-flight prefills it owns still take, then those of the
        prefills no chip owns: vLLM's reservation against an async load, split by owner."""
        count = len(self.prefills)
        if self.reserves is not None and self.reserves[0] == count:
            return self.reserves[1]
        chips = len(self.requests)
        held = [0] * (chips + 1)
        remains: dict[str, tuple[tuple[int, int], int]] = {}
        if self.remaining is not None:
            for request in self.prefills:
                name = request.request_id
                shape = (request.num_computed_tokens, request.num_tokens)
                known = self.remains.get(name)
                fresh = known is not None and known[0] == shape
                blocks = known[1] if fresh else self.remaining(request)
                remains[name] = (shape, blocks)
                owner = self.owners.get(name)
                held[chips if owner is None else owner] += blocks
        self.reserves, self.remains = (count, held), remains
        return held

    def reservation(self, chip: int) -> int:
        """The remaining blocks of in-flight prefills that an async load keeps free on `chip`:
        those `chip` owns or no chip owns, as a prefill takes its blocks on its owner alone."""
        held = self.reserved()
        return held[chip] + held[-1]

    @override
    def new_step_starts(self) -> None:
        super().new_step_starts()
        self.settle()

    @override
    def get_computed_blocks(  # pyright: ignore[reportUnknownParameterType]
        self, request: Request, max_cache_hit_length: int | None = None
    ):
        owner = self.owner(request)
        searched, self.searched = self.searched, None
        if max_cache_hit_length is not None:
            with self.on(owner):
                blocks, tokens, junction = super().get_computed_blocks(
                    request, max_cache_hit_length
                )
        elif searched is not None and searched[:2] == (request.request_id, owner):
            blocks, tokens, junction = searched[2]
        else:
            blocks, tokens, junction = self.search(request, owner)
        return blocks, tokens, self.exits.keep(request, junction)

    @override
    def get_computed_blocks_for_connector(self, request: Request):  # pyright: ignore[reportUnknownParameterType]
        with self.on(self.owner(request)):
            return super().get_computed_blocks_for_connector(request)

    @override
    def allocate_slots(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        **kwargs: Any,
    ) -> KVCacheBlocks | None:
        """vLLM's allocation on the request's owner, and its mirrors on every other chip when the
        step runs its rows on every chip, its blocks cached once the step ended; refuses, changing
        nothing, when a chip lacks them or no chip admits the request."""
        rid = request.request_id
        if (
            num_new_computed_tokens == 0
            and new_computed_blocks is None
            and num_lookahead_tokens == 0
            and num_external_computed_tokens == 0
            and not kwargs
            and num_new_tokens <= self.shared
            and request.status is RequestStatus.RUNNING
            and (quiet := self.quiet.get(rid)) is not None
            and (not self.leases or rid not in self.leases)
        ):
            num_computed = request.num_computed_tokens
            if self.rows is not None and (rid in self.non_unit or rid not in self.taken):
                self.stale.add(rid)
            self.searched = None
            max_len = self.max_model_len
            computed = num_computed if num_computed < max_len else max_len
            main = computed + num_new_tokens
            need = main if main < max_len else max_len
            processed = computed - request.num_in_flight_tokens
            if processed < 0:
                processed = 0
            if need <= quiet.least and processed < quiet.first:
                frontier = num_computed + num_new_tokens
                num_toks = len(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                self.frontiers[rid].append(frontier if frontier < num_toks else num_toks)
                return self.empty_kv_cache_blocks
            return self.decode(request, num_new_tokens, quiet, computed, main, need, processed)
        if self.rows is not None:
            self.stale.add(rid)
        self.searched = None
        allocated = self.allocate(
            request,
            (num_new_tokens, num_new_computed_tokens, num_external_computed_tokens),
            (new_computed_blocks, num_lookahead_tokens),
            **kwargs,
        )
        self.bound(rid)
        return allocated

    def bound(self, request: str, changed: Iterable[int] | None = None) -> None:
        """Keeps `request`'s bounds of its blocks now, after an allocation changed them, or the
        blocks of the groups `changed` alone."""
        rules = self.rules
        if rules is None:
            self.quiet.pop(request, None)
            return
        before = self.quiet.get(request)
        quiet = Quiet.of(rules, request, before, changed)
        if quiet is None:
            self.quiet.pop(request, None)
        elif quiet is not before:
            self.quiet[request] = quiet

    def short(self, chip: int, counts: Iterable[int]) -> bool:
        """Whether `chip` lacks the blocks of a class that `counts`, each vLLM group's new blocks,
        take there."""
        queue = self.block_pool.free_block_queue
        need = [0] * len(queue.classes.places)
        for group, count in enumerate(counts):
            need[queue.classes.groups[group]] += count
        return not queue.fits_needs(chip, need)

    def need(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        """vLLM's coordinator's count of a request's new blocks of every group, and vLLM's sentinel
        of a refusal, more blocks than the pool holds, when the owner lacks those of a class."""
        counts = self.counts(
            request_id,
            num_tokens,
            new_computed_blocks,
            num_encoder_tokens,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap,
            prefill_end,
        )
        owner = self.block_pool.free_block_queue.owner
        if owner is not None and self.short(owner, counts):
            return self.block_pool.num_gpu_blocks + 1
        return sum(counts)

    def counts(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> list[int]:
        """vLLM's count of a request's new blocks of each group."""
        coordinator = self.coordinator
        if coordinator.retention_interval != 0:
            prefill_end = 0
        managers = coordinator.single_type_managers
        if (
            any(isinstance(single, CrossAttentionManager) for single in managers)
            or num_encoder_tokens
        ):
            raise NotImplementedError("a cache of classes holds no cross-attention group")
        counts = [
            single.get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                new_computed_blocks[group],
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
                prefill_end=prefill_end,
            )
            for group, single in enumerate(managers)
        ]
        return counts

    def decode(
        self,
        request: Request,
        tokens: int,
        quiet: Quiet,
        computed: int | None = None,
        main: int | None = None,
        need: int | None = None,
        processed: int | None = None,
    ) -> KVCacheBlocks | None:
        rid = request.request_id
        if computed is None:
            computed = min(request.num_computed_tokens, self.max_model_len)
            main = computed + tokens
            need = min(main, self.max_model_len)
            processed = max(0, computed - request.num_in_flight_tokens)
        assert main is not None and need is not None and processed is not None
        allocated = self.empty_kv_cache_blocks
        if need > quiet.least or processed >= quiet.first:
            managers, owner, queue = (
                self.coordinator.single_type_managers,
                self.owners[rid],
                self.block_pool.free_block_queue,
            )
            n_mgr = len(managers)
            fast_sw = getattr(self, "_fast_sw", None)
            if (
                fast_sw is not None
                and self.rules is not None
                and self.block_pool.metrics_collector is None
            ):
                (
                    fg,
                    f_single,
                    f_block,
                    f_win_off,
                    f_null,
                    f_req_blocks,
                    f_cls,
                    f_need_cls,
                    f_others,
                ) = fast_sw
                q_proc, q_slots, q_held = quiet.processed, quiet.slots, quiet.held
                block_pool = self.block_pool
                qp_fg = q_proc[fg]
                qs_fg = q_slots[fg]
                p_fg = processed >= qp_fg
                s_fg = need > qs_fg
                if (
                    (p_fg or s_fg)
                    and (not p_fg or processed < qp_fg + f_block)
                    and (not s_fg or need <= qs_fg + f_block)
                ):
                    only_fg = True
                    for og in f_others:
                        if processed >= q_proc[og] or need > q_slots[og]:
                            only_fg = False
                            break
                    if only_fg and not (
                        f_single._partial_hit_reqs and rid in f_single._partial_hit_reqs  # pyright: ignore[reportPrivateUsage]
                    ):
                        blocks = f_req_blocks[rid]
                        if p_fg and s_fg:
                            first = q_held[fg]
                            if first < len(blocks):
                                blk = blocks[first]
                                if (
                                    not blk.is_null
                                    and blk.ref_cnt == 1
                                    and blk.block_hash is None
                                    and (blk.pool is None or blk.pool is block_pool._weak_self)
                                    and queue.groups[blk.block_id] == fg
                                ):
                                    blocks[first] = f_null
                                    blocks.append(blk)
                                    queue.lost[owner][f_cls] += 1
                                    if f_single._record_new_block_ids:  # pyright: ignore[reportPrivateUsage]
                                        f_single.new_block_ids.append(blk.block_id)
                                    q_slots[fg] = qs_fg + f_block
                                    nxt, n_blk = first + 1, len(blocks)
                                    while nxt < n_blk and blocks[nxt] is f_null:
                                        nxt += 1
                                    q_held[fg] = nxt
                                    q_proc[fg] = (
                                        (nxt + 1) * f_block + f_win_off
                                        if nxt < n_blk
                                        else float("inf")
                                    )
                                    quiet.least, quiet.first = min(q_slots), min(q_proc)
                                    frontier = request.num_computed_tokens + tokens
                                    num_toks = len(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                                    self.frontiers[rid].append(
                                        frontier if frontier < num_toks else num_toks
                                    )
                                    recycled_fast: list[list[KVCacheBlock]] = [
                                        [] for _ in range(n_mgr)
                                    ]
                                    recycled_fast[fg] = [blk]
                                    return KVCacheBlocks(tuple(recycled_fast))
                        elif p_fg:
                            first = q_held[fg]
                            if first < len(blocks):
                                blk = blocks[first]
                                if not blk.is_null:
                                    blocks[first] = f_null
                                    if blk.pool is None or blk.pool is block_pool._weak_self:
                                        blk.ref_cnt -= 1
                                        if blk.ref_cnt == 0:
                                            if (
                                                queue.dynamic is None
                                                and (
                                                    blk.block_hash is None
                                                    or not block_pool.enable_caching
                                                )
                                                and queue.groups[blk.block_id] == fg
                                            ):
                                                queue.freed[owner][fg].append(blk)
                                                queue.free[owner][f_cls] += 1
                                            else:
                                                queue.free_one(
                                                    blk,
                                                    cached=blk.block_hash is not None
                                                    and block_pool.enable_caching,
                                                )
                                    else:
                                        block_pool.free_blocks([blk])
                                    nxt, n_blk = first + 1, len(blocks)
                                    while nxt < n_blk and blocks[nxt] is f_null:
                                        nxt += 1
                                    q_held[fg] = nxt
                                    q_proc[fg] = (
                                        (nxt + 1) * f_block + f_win_off
                                        if nxt < n_blk
                                        else float("inf")
                                    )
                                    quiet.first = min(q_proc)
                                    frontier = request.num_computed_tokens + tokens
                                    num_toks = len(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                                    self.frontiers[rid].append(
                                        frontier if frontier < num_toks else num_toks
                                    )
                                    return allocated
                        else:
                            if queue.dynamic is None:
                                if queue.free[owner][f_cls] <= 0:
                                    return None
                                bucket = queue.freed[owner][fg]
                                if bucket:
                                    new_blk = bucket.pop()
                                    queue.free[owner][f_cls] -= 1
                                    queue.lost[owner][f_cls] += 1
                                    new_blk.ref_cnt += 1
                                else:
                                    new_blk = block_pool.take_one(owner, fg)
                            else:
                                if not queue.fits_needs(owner, f_need_cls):
                                    return None
                                new_blk = block_pool.take_one(owner, fg)
                            blocks.append(new_blk)
                            if f_single._record_new_block_ids:  # pyright: ignore[reportPrivateUsage]
                                f_single.new_block_ids.append(new_blk.block_id)
                            q_slots[fg] = qs_fg + f_block
                            quiet.least = min(q_slots)
                            if q_held[fg] == len(blocks) - 1:
                                q_proc[fg] = (q_held[fg] + 1) * f_block + f_win_off
                                quiet.first = min(q_proc)
                            frontier = request.num_computed_tokens + tokens
                            num_toks = len(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                            self.frontiers[rid].append(
                                frontier if frontier < num_toks else num_toks
                            )
                            recycled_grow: list[list[KVCacheBlock]] = [[] for _ in range(n_mgr)]
                            recycled_grow[fg] = [new_blk]
                            return KVCacheBlocks(tuple(recycled_grow))
            if (
                processed >= quiet.first
                and need > quiet.least
                and self.rules is not None
                and self.block_pool.metrics_collector is None
            ):
                rules = self.rules
                q_proc, q_slots, q_held = quiet.processed, quiet.slots, quiet.held
                block_pool, q_groups = self.block_pool, queue.groups
                hits: list[tuple[int, Any, Any, list[KVCacheBlock], int, KVCacheBlock, bool]] = []
                ok = True
                for g in range(n_mgr):
                    p_hit, s_hit = processed >= q_proc[g], need > q_slots[g]
                    if not (p_hit or s_hit):
                        continue
                    if not (p_hit and s_hit):
                        ok = False
                        break
                    single, rule = rules[g]
                    if (
                        rule.window is None
                        or need > q_slots[g] + rule.block
                        or processed >= q_proc[g] + rule.block
                        or (single._partial_hit_reqs and rid in single._partial_hit_reqs)  # pyright: ignore[reportPrivateUsage]
                    ):
                        ok = False
                        break
                    blocks, first = single.req_to_blocks[rid], q_held[g]
                    if first >= len(blocks):
                        ok = False
                        break
                    blk = blocks[first]
                    if blk.is_null:
                        ok = False
                        break
                    can_recycle = (
                        blk.ref_cnt == 1
                        and blk.block_hash is None
                        and (blk.pool is None or blk.pool is block_pool._weak_self)
                        and q_groups[blk.block_id] == g
                    )
                    hits.append((g, single, rule, blocks, first, blk, can_recycle))
                if ok and hits:
                    cls_groups = queue.classes.groups
                    if len(hits) == 1 and hits[0][6]:
                        g, single, rule, blocks, first, blk, _ = hits[0]
                        null = single._null_block  # pyright: ignore[reportPrivateUsage]
                        blocks[first] = null
                        blocks.append(blk)
                        queue.lost[owner][cls_groups[g]] += 1
                        if single._record_new_block_ids:  # pyright: ignore[reportPrivateUsage]
                            single.new_block_ids.append(blk.block_id)
                        q_slots[g] += rule.block
                        nxt, n_blk = first + 1, len(blocks)
                        while nxt < n_blk and blocks[nxt] is null:
                            nxt += 1
                        q_held[g] = nxt
                        q_proc[g] = (
                            (nxt + 1) * rule.block + rule.window - 1 + rule.retained
                            if nxt < n_blk
                            else float("inf")
                        )
                        quiet.least, quiet.first = min(q_slots), min(q_proc)
                        frontier = request.num_computed_tokens + tokens
                        num_toks = len(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                        self.frontiers[rid].append(frontier if frontier < num_toks else num_toks)
                        recycled: list[list[KVCacheBlock]] = [[] for _ in range(n_mgr)]
                        recycled[g] = [blk]
                        return KVCacheBlocks(tuple(recycled))
                    free_one = queue.free_one
                    caching = block_pool.enable_caching
                    is_dyn = queue.dynamic is not None
                    for g, single, rule, blocks, first, blk, _ in hits:
                        null = single._null_block  # pyright: ignore[reportPrivateUsage]
                        blocks[first] = null
                        if is_dyn and (blk.pool is None or blk.pool is block_pool._weak_self):
                            blk.ref_cnt -= 1
                            if blk.ref_cnt == 0:
                                free_one(blk, cached=blk.block_hash is not None and caching)
                        else:
                            block_pool.free_blocks([blk])
                        nxt, n_blk = first + 1, len(blocks)
                        while nxt < n_blk and blocks[nxt] is null:
                            nxt += 1
                        q_held[g] = nxt
                        q_proc[g] = (
                            (nxt + 1) * rule.block + rule.window - 1 + rule.retained
                            if nxt < n_blk
                            else float("inf")
                        )
                    need_cls = [0] * len(queue.classes.places)
                    for g, _, _, _, _, _, _ in hits:
                        need_cls[cls_groups[g]] += 1
                    if not queue.fits_needs(owner, need_cls):
                        quiet.first = min(q_proc)
                        return None
                    recycled = [[] for _ in range(n_mgr)]
                    take_one = block_pool.take_one
                    for g, single, rule, blocks, _, _, _ in hits:
                        new_blk = take_one(owner, g)
                        blocks.append(new_blk)
                        if single._record_new_block_ids:  # pyright: ignore[reportPrivateUsage]
                            single.new_block_ids.append(new_blk.block_id)
                        q_slots[g] += rule.block
                        recycled[g] = [new_blk]
                    quiet.least, quiet.first = min(q_slots), min(q_proc)
                    frontier = request.num_computed_tokens + tokens
                    num_toks = len(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                    self.frontiers[rid].append(frontier if frontier < num_toks else num_toks)
                    return KVCacheBlocks(tuple(recycled))
            passed = [g for g, bound in enumerate(quiet.processed) if processed >= bound]
            grown = [g for g, slots in enumerate(quiet.slots) if need > slots]
            end = max(request.num_prompt_tokens, request.num_tokens - 1)
            prefill_end = end if self.coordinator.retention_interval == 0 else 0
            new: list[list[KVCacheBlock]] = [[] for _ in managers]
            with self.on(owner):
                for group in passed:
                    managers[group].remove_skipped_blocks(rid, processed, request.num_prompt_tokens)
                counts = [0] * n_mgr
                for group in grown:
                    counts[group] = managers[group].get_num_blocks_to_allocate(
                        rid, need, [], computed, computed, main, prefill_end=prefill_end
                    )
                refused = any(counts) and self.short(owner, counts)
                if not refused:
                    for group in grown:
                        new[group] = managers[group].allocate_new_blocks(rid, need, main)
            self.bound(rid, passed if refused else {*passed, *grown})
            if refused:
                return None
            allocated = self.create_kv_cache_blocks(tuple(new))
        self.frontiers[rid].append(min(request.num_computed_tokens + tokens, request.num_tokens))
        return allocated

    def allocate(
        self,
        request: Request,
        tokens: tuple[int, int, int],
        computed: tuple[KVCacheBlocks | None, int],
        **kwargs: Any,
    ) -> KVCacheBlocks | None:
        """`allocate_slots` through vLLM's managers: the request's `tokens`, new, newly computed
        and externally computed, and its newly `computed` blocks and lookahead tokens."""
        num_new_tokens, num_new_computed_tokens, num_external_computed_tokens = tokens
        new_computed_blocks, num_lookahead_tokens = computed
        owner = self.owner(request)
        self.searched = None
        if request.request_id not in self.owners:
            return None
        # vLLM reserves every chip's prefills in flight against an async load.
        if kwargs.get("reserved_blocks"):
            kwargs["reserved_blocks"] -= sum(self.reserved()) - self.reservation(owner)
        start = request.num_computed_tokens + num_new_computed_tokens + num_external_computed_tokens
        end = start + num_new_tokens
        held = request.request_id in self.leases
        # A cached prefix is copied to every chip when enough of the prompt is left to run there.
        resumes = (
            self.resumed is not None
            and not held
            and start > 0
            and request.num_prompt_tokens - start >= self.resumed
        )
        # Start with empty history or continue the mirrors this request already owns.
        chunked = self.parts and num_new_tokens > self.shared and (start == 0 or held or resumes)
        queue = self.block_pool.free_block_queue
        lease = self.leases.get(request.request_id) or [
            [] if chip == owner else [[] for _ in self.tables] for chip in range(len(queue.queues))
        ]
        # Each chip's mirrors past the window of the step's first row, and those it lacks.
        reaches = [table.reach(start, end) for table in self.tables]
        if chunked:
            for chip, tables in enumerate(lease):
                if not tables:
                    continue
                # A group's stale mirrors return to its class before its lacking ones take any.
                lacking = [
                    sum(index >= len(blocks) or blocks[index] is None for index in reach)
                    - sum(
                        block is not None and index < reach.start
                        for index, block in enumerate(blocks)
                    )
                    for blocks, reach in zip(tables, reaches, strict=True)
                ]
                if self.short(chip, lacking):
                    if not resumes:
                        return None
                    # A resumed request short of mirrors stays on its owner.
                    chunked = False
                    break
        # A load's blocks vLLM caches once it ends; every other step's, `ended` does.
        loading = kwargs.pop("delay_cache_blocks", False)
        with self.on(owner):
            allocated = super().allocate_slots(
                request,
                num_new_tokens,
                num_new_computed_tokens,
                new_computed_blocks,
                num_lookahead_tokens,
                num_external_computed_tokens,
                delay_cache_blocks=True,
                **kwargs,
            )
        if allocated is None:
            return None
        if self.eviction == "resume" and request.num_computed_tokens == 0 and start > 0:
            self.resume(request, start)
        if not loading:
            self.frontiers[request.request_id].append(min(end, request.num_tokens))
        if not chunked:
            self.release(request.request_id)
            return allocated
        for chip, tables in enumerate(lease):
            if not tables:
                continue
            for blocks, reach in zip(tables, reaches, strict=True):
                stale = [block for block in blocks[: reach.start] if block is not None]
                blocks[: reach.start] = [None] * min(reach.start, len(blocks))
                self.block_pool.free_blocks(stale)
                blocks.extend([None] * (reach.stop - len(blocks)))
            for group, (blocks, reach) in enumerate(zip(tables, reaches, strict=True)):
                lacking = [index for index in reach if blocks[index] is None]
                with self.on(chip):
                    taken = self.block_pool.take(len(lacking), group)
                for index, block in zip(lacking, taken, strict=True):
                    blocks[index] = block
                self.leased.extend(block.block_id for block in taken)
        self.leases[request.request_id] = lease
        return allocated

    def resume(self, request: Request, position: int) -> None:
        """`request` resumes at `position` of a cached prefix: it keeps the tails there, and the
        tails of the `TAIL` positions below that it does not keep go first when the chip evicts."""
        self.exits.kept.setdefault(request.request_id, window.Kept()).resumed = position
        step = self.exits.block
        below = position // step * step
        positions = self.positions(request)
        passed = {below - back for back in range(step, window.TAIL + 1, step) if below > back}
        keeps = {block.block_id for block in self.tails(request, positions)}
        self.block_pool.free_block_queue.demote(
            block
            for block in self.tails(request, passed - positions)
            if block.block_id not in keeps
        )

    def tails(self, request: Request, positions: Iterable[int]) -> list[KVCacheBlock]:
        """The owner's cached blocks of `request`'s windowed groups that a resume at each of
        `positions` reads."""
        owner = self.owners.get(request.request_id)
        hashes, hashed = request.block_hashes, self.exits.hashed
        found: list[KVCacheBlock] = []
        if owner is None:
            return found
        with self.on(owner):
            for group, single in enumerate(self.coordinator.single_type_managers):
                if not isinstance(single, window.Manager) or not type(single).prefix_cacheable(
                    single.manager_config
                ):
                    continue
                size = single.block_size
                params = cast("SlidingWindowManager.Params", single.manager_config.params)
                # vLLM's contiguous blocks a hit of a sliding window needs before its boundary.
                need = -(-(params.sliding_window - 1) // size)
                for position in positions:
                    for index in range(max(0, position // size - need), position // size):
                        at = (index + 1) * size // hashed - 1
                        cached = (
                            self.block_pool.get_cached_block(hashes[at], [group])
                            if at < len(hashes)
                            else None
                        )
                        if cached is not None:
                            found.append(cached[0])
        return found

    def positions(self, request: Request) -> set[int]:
        """The positions whose tails `request` keeps (`window.Exits.positions`)."""
        return self.exits.positions(
            request,
            replay_boundaries(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
            ),
        )

    def uncache(self, request: Request) -> None:
        """Uncaches the blocks only `request` holds at or past the last position whose tails it
        keeps, in a cache whose windows keep no tail elsewhere."""
        managers = self.coordinator.single_type_managers
        if not any(isinstance(single, window.Manager) for single in managers):
            return
        # A hit resumes at most at the last kept position, so it reads no block from there on.
        last = max(self.positions(request), default=0)
        rid = request.request_id
        evict: set[int] = set()
        for single in managers:
            if not type(single).prefix_cacheable(single.manager_config):
                continue
            blocks = single.req_to_blocks.get(rid)
            if not blocks:
                continue
            start = (last + single.block_size - 1) // single.block_size if last > 0 else 0
            for block in blocks[start:]:
                if block.ref_cnt == 1 and block.block_hash is not None and not block.is_null:
                    evict.add(block.block_id)
        if evict:
            self.block_pool.evict_blocks(evict)

    def advance_cached(self, request: Request, target: int) -> None:
        """Advance `request`'s cached token mark to `target`, skipping full block registration
        when `target` rounds within blocks already cached and does not cross the prompt end."""
        rid = request.request_id
        cached_val = self.cached.get(rid, -1)
        rounding = self.rounding
        if rounding is not None:
            rounded = target - (target % rounding)
            if (
                target > cached_val
                and rounded <= self.rounded.get(rid, -1)
                and not (cached_val < request.num_prompt_tokens <= target)
            ):
                if self.rows is not None and not (
                    request.status is RequestStatus.RUNNING
                    and request.num_computed_tokens >= request.num_prompt_tokens
                    and request.num_computed_tokens >= len(request._all_token_ids) - 1  # pyright: ignore[reportPrivateUsage]
                    and self.taken.get(rid) == 1
                ):
                    self.stale.add(rid)
                self.searched = None
                self.cached[rid] = target
                return
            if target <= cached_val and rounded <= self.rounded.get(rid, -1):
                return
        if target > cached_val or rounding is None:
            self.cache_blocks(request, target)

    @override
    def estimate_cached_tokens(self, request: Request) -> int:
        # A group's cached blocks cover a growing prefix: its last one holds its most tokens.
        cached: int | None = None
        for group, blocks in zip(
            self.kv_cache_config.kv_cache_groups,
            self.get_blocks(request.request_id).blocks,
            strict=True,
        ):
            if not group.prefix_cacheable or issubclass(group.manager_cls, CrossAttentionManager):
                continue
            held = (block.block_hash_num_tokens for block in reversed(blocks))
            tokens = next((tokens for tokens in held if tokens), 0)
            cached = tokens if cached is None else min(cached, tokens)
        return cached or 0

    @override
    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """vLLM's caching, skipped for tokens that round down within those a call took already:
        every group cached its blocks there, and the prompt tail's partial entry is in place."""
        rid = request.request_id
        if self.rows is not None:
            self.stale.add(rid)
        self.searched = None
        rounding = self.rounding
        if rounding is None:
            super().cache_blocks(request, num_computed_tokens)
        else:
            rounded = num_computed_tokens - (num_computed_tokens % rounding)
            if rounded > self.rounded.get(rid, -1):
                super().cache_blocks(request, num_computed_tokens)
                self.rounded[rid] = rounded
        cached = self.cached.get(rid, -1)
        if num_computed_tokens > cached:
            if cached < request.num_prompt_tokens <= num_computed_tokens:
                self.exits.record(request)
            self.cached[rid] = num_computed_tokens

    def abort(self, request: Request) -> None:
        """The request's pending steps failed: none of their blocks becomes a prefix, and every
        block of the request returns, those cached before them still cached."""
        self.free(request)

    def release(self, request: str) -> None:
        """Frees the request's mirrors, for their groups to take first: they cache nothing."""
        self.block_pool.free_blocks(self.unlease(request))

    def unlease(self, request: str) -> list[KVCacheBlock]:
        """The request's mirrors, which it holds no more."""
        lease = self.leases.pop(request, None)
        if lease is None:
            return []
        return [
            block for tables in lease for blocks in tables for block in blocks if block is not None
        ]

    def mirrors(self, requests: Iterable[str]) -> dict[str, list[list[list[int]]]]:
        """The mirrors of each of `requests` that leases them, by block ID, 0 for none."""
        return {
            request: [
                [[0 if block is None else block.block_id for block in blocks] for blocks in tables]
                for tables in lease
            ]
            for request in requests
            if (lease := self.leases.get(request)) is not None
        }

    @override
    def free(self, request: Request) -> None:
        if self.eviction == "resume":
            self.uncache(request)
        super().free(request)
        self.release(request.request_id)
        if self.eviction == "resume":
            self.block_pool.free_block_queue.refresh(self.tails(request, self.positions(request)))
        self.forget(request.request_id)

    @override
    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """vLLM's blocks of a finished request whose last step may still run, its mirrors and its
        resume tails among them, which vLLM frees once that step ended, the tails last."""
        tails: list[KVCacheBlock] = []
        if self.eviction == "resume":
            self.uncache(request)
            tails = self.tails(request, self.positions(request))
            self.block_pool.touch(tails)
        mirrors = self.unlease(request.request_id)
        blocks = super().pop_blocks_for_free(request)
        self.forget(request.request_id)
        return [*tails, *mirrors, *blocks]

    def forget(self, request: str, *, keep_cache: bool = False) -> None:
        """Drops the state of a request whose blocks the manager holds no more."""
        self.changed(request)
        chip = self.owners.pop(request, None)
        if chip is not None:
            self.requests[chip] -= 1
            if self.rows is not None and request in self.taken:
                self.weigh(request, chip, None)
        _ = self.held.pop(request, None)
        _ = self.frontiers.pop(request, None)
        _ = self.quiet.pop(request, None)
        _ = self.cached.pop(request, None)
        _ = self.rounded.pop(request, None)
        _ = self.exits.kept.pop(request, None)
        if not keep_cache:
            _ = self.floors.pop(request, None)
            cached = self.block_pool.cached_block_hash_to_block
            if isinstance(cached, Cached):
                cached.forget(request)


@dataclass
class Postponed(ModelRunnerOutput):
    """A step's output, with the requests whose row the step after it left out: their token waited
    for its whole row's draw as that step launched, so it computed none of their tokens."""

    postponed: frozenset[str] = frozenset()


@dataclass
class Mirrored(SchedulerOutput):
    """vLLM's step, with the mirrors of each request whose rows it runs on every chip: for each
    chip, empty on the owner's, a block table of each vLLM group, 0 where its rows read nothing;
    and the blocks among them it leased anew."""

    mirrors: dict[str, list[list[list[int]]]] = field(default_factory=dict)
    leased: list[int] = field(default_factory=list)


class Owning:
    """A scheduler whose cache manager allocates by owner when the worker published chips, and
    that runs a postponed row again: the step after the output it is postponed in gives back the
    token it scheduled for the row, as for a rejected draft."""

    # The published decoder's launch prefix, which `additional_config` cannot hold.
    prefix: Prefixes | None = None
    # The published decoder's prompt-piece limit per chip launch, cached once probed or supplied.
    pieces: int | None = None
    # The hand-off trace, which logs each refusal of a placed waiting prompt for its chip's blocks.
    handoffs: Trace | None = None

    @classmethod
    def prompt_pieces(cls, default: int) -> int:
        """Prompt pieces a chip's launch holds: the engine's published limit, or probed once
        from its launch prefix, falling back to `default` when no decoder is published."""
        if cls.pieces is not None and cls.pieces > 0:
            return cls.pieces
        if cls.prefix is None:
            return default
        try:
            probe = cls.prefix([(0, 0, 2)])
            count = 1
            while count < 32 and len(probe.ends((0, 0, 2), False)) <= 1:
                probe.push((0, 0, 2), False)
                count += 1
        except (OSError, ValueError, NotImplementedError, AttributeError):
            return default
        cls.pieces = count
        return count

    def __init__(
        self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, *args: Any, **kwargs: Any
    ) -> None:
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)  # pyright: ignore[reportCallIssue]
        from furiosa_opt_vllm.offload.trace import Trace  # noqa: PLC0415

        self.handoffs = Trace.open(Section.parse(vllm_config).trace)
        self.replace = Section.parse(vllm_config).replace
        # Each placed hand-off's steps its chip has refused its blocks in a row.
        self.refused: dict[str, int] = {}
        stated = published(vllm_config)
        if stated is None:
            return
        chips, shared = stated
        groups = len(kv_cache_config.kv_cache_groups)
        held = classes(vllm_config) or Classes.one(kv_cache_config.num_blocks // chips, groups)
        # Each class's blocks of a chip's run hold its groups' blocks of a request.
        for klass, (first, end) in enumerate(held.places):
            members = [
                group
                for at, group in enumerate(kv_cache_config.kv_cache_groups)
                if held.groups[at] == klass
            ]
            requests = get_max_concurrency_for_kv_cache_config(
                vllm_config,
                replace(kv_cache_config, num_blocks=end - first, kv_cache_groups=members),
            )
            if requests < 1:
                raise ValueError(
                    f"a chip's {end - first} cache blocks of class {klass} hold {requests:.2f} "
                    + f"requests of the model's {vllm_config.model_config.max_model_len} tokens, "
                    + "and each request takes all its blocks from one chip; raise the cache's "
                    + "blocks or lower max_model_len"
                )
        scheduler = cast("VllmScheduler", self)
        manager = scheduler.kv_cache_manager
        reserve = cast("dict[str, Any]", vllm_config.additional_config).get(RESERVE, 0)
        section = Section.parse(vllm_config)
        Manager.install(
            manager,
            kv_cache_config,
            chips,
            shared,
            reserve,
            section.prefix_spread,
            section.spread,
            section.eviction,
            classes=classes(vllm_config),
            step=section.owner_rows,
        )
        installed = cast("Manager", manager)
        installed.prefills = scheduler._inflight_prefills  # pyright: ignore[reportPrivateUsage]
        installed.remaining = scheduler._request_remaining_blocks  # pyright: ignore[reportPrivateUsage]
        # The least free blocks of each chip's class since the last line, and when it was.
        self.least: list[list[int]] | None = None
        self.logged = time.monotonic()
        # The engine's tables share storage, as a mixed-precision cache's groups do: vLLM records
        # the new blocks for the worker to zero, of which `mirrored` keeps the stale ones.
        scheduler.needs_kv_cache_zeroing = True
        # Bound each windowed group's admission cap by a single request's in-flight tokens,
        # not the whole batch's `max_num_batched_tokens`.
        sched = vllm_config.scheduler_config
        chunk = sched.max_num_batched_tokens
        if sched.max_num_scheduled_tokens is not None:
            cap = sched.max_num_scheduled_tokens
            chunk = min(
                chunk,
                max(1, cap // chips) if section.cap == "always" and not section.spread else cap,
            )
        if sched.long_prefill_token_threshold > 0:
            chunk = min(chunk, sched.long_prefill_token_threshold)
        batches = getattr(vllm_config, "max_concurrent_batches", 2 if sched.async_scheduling else 1)
        inflight = chunk * batches
        context = vllm_config.model_config.max_model_len
        for single, group in zip(
            manager.coordinator.single_type_managers,
            kv_cache_config.kv_cache_groups,
            strict=True,
        ):
            zeroed = any(
                isinstance(s, AttentionSpec) for s in group.distinct_specs
            ) and not isinstance(single, CircularBufferManager)
            single._record_new_block_ids = zeroed  # pyright: ignore[reportPrivateUsage]
            if isinstance(single, SlidingWindowManager):
                limit = type(single).max_admission_blocks(
                    single.manager_config, single.block_size, inflight, context
                )
                if hasattr(single, "max_admission_blocks_per_request"):
                    single.max_admission_blocks_per_request = limit
                elif hasattr(single, "_max_admission_blocks_per_request"):
                    single._max_admission_blocks_per_request = limit  # pyright: ignore[reportPrivateUsage]

    def shutdown(self) -> None:
        super().shutdown()  # pyright: ignore[reportAttributeAccessIssue]
        if self.handoffs is not None:
            self.handoffs.close()

    def schedule(self, *args: Any, **kwargs: Any) -> SchedulerOutput:
        requests = cast("VllmScheduler", cast("object", self)).requests
        self.refused = {name: steps for name, steps in self.refused.items() if name in requests}
        output = self.mirrored(cast("SchedulerOutput", super().schedule(*args, **kwargs)))  # pyright: ignore[reportAttributeAccessIssue]
        self.log()
        return output

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        """vLLM's check, and a skip of a prompt whose chip lacks its blocks: vLLM ends a step's
        waiting scan at the first allocation a chip refuses."""
        return super()._handle_blocked_waiting_request(request) and self.fits(request)  # pyright: ignore[reportAttributeAccessIssue]

    def asleep(self, request: Request) -> bool:
        """Whether the connector finds no tokens of `request` until its prefill server publishes
        its record."""
        connector = cast("VllmScheduler", cast("object", self)).connector
        side = getattr(connector, "connector_scheduler", None)
        asleep = getattr(side, "asleep", None)
        return asleep is not None and bool(asleep(request))

    def fits(self, request: Request) -> bool:
        """Whether a waiting prompt's chip holds the blocks of each class its prompt past the
        chip's cached prefix takes, a hand-off's with vLLM's reservation for an async load free
        and a computed prompt's whole as vLLM's full-sequence check counts it; a hand-off takes its
        chip here. An unplaced, started, leased, block-holding or asleep request fits."""
        scheduler = cast("VllmScheduler", cast("object", self))
        manager = scheduler.kv_cache_manager
        if not isinstance(manager, Manager) or request.num_computed_tokens:
            return True
        name = request.request_id
        owner = manager.owners.get(name)
        loads = handed(request)
        if owner is None and not loads:
            return True
        if name in manager.leases or scheduler._holds_kv_blocks(request):  # pyright: ignore[reportPrivateUsage]
            return True
        if self.asleep(request):
            return True
        if owner is None:
            owner = manager.owner(request)
            if name not in manager.owners:
                return True
        searched = manager.searched
        found = (
            searched[2]
            if searched is not None and searched[:2] == (name, owner)
            else manager.search(request, owner)
        )
        reserved = None
        if loads:
            spec_blocks = scheduler._spec_decode_step_blocks  # pyright: ignore[reportPrivateUsage]
            reserved = (
                manager.reservation(owner)
                + (spec_blocks() if callable(spec_blocks) else spec_blocks)
                + self.watermark()
            )
        if manager.fits(request, owner, found, reserved, None if loads else self.whole):
            _ = self.refused.pop(name, None)
            return True
        if self.handoffs is not None:
            self.handoffs("refused", name, owner)
        steps = self.refused[name] = self.refused.get(name, 0) + 1
        if not loads or self.replace is None or steps <= self.replace:
            return False
        # A hand-off its chip refused `replace` steps in a row takes another chip.
        del self.refused[name]
        manager.forget(name, keep_cache=True)
        manager.barred = owner
        try:
            _ = manager.owner(request)
        finally:
            manager.barred = None
        return self.fits(request)

    def watermark(self) -> int:
        """The blocks vLLM keeps free past a waiting request's while any request runs."""
        scheduler = cast("VllmScheduler", cast("object", self))
        return scheduler.kv_cache_manager.watermark_blocks if scheduler.running else 0

    def whole(self) -> int | None:
        """The blocks vLLM's full-sequence check keeps free past a new prompt's, `None` without
        the check."""
        scheduler = cast("VllmScheduler", cast("object", self))
        return self.watermark() if scheduler.scheduler_reserve_full_isl else None

    def log(self) -> None:
        """Keeps each chip's least free blocks of each class since the last line, and logs them
        with the free blocks now every `LOGGED` seconds."""
        manager = cast("VllmScheduler", cast("object", self)).kv_cache_manager
        if not isinstance(manager, Manager):
            return
        queue = manager.block_pool.free_block_queue
        free = [
            [queue.available(chip, klass) for klass in range(len(queue.classes.places))]
            for chip in range(len(queue.queues))
        ]
        least = (
            free
            if self.least is None
            else [list(map(min, held, now)) for held, now in zip(self.least, free, strict=True)]
        )
        now = time.monotonic()
        if now - self.logged < LOGGED:
            self.least = least
            return
        logger.info(
            "free cache blocks by chip and class: %s, least since the last line: %s", free, least
        )
        if queue.dynamic is None:
            for chip, held in enumerate(least):
                for klass, other in ((0, 1), (1, 0)):
                    if len(held) == 2 and held[klass] == 0 and held[other] > 0:
                        logger.warning(
                            "chip %d ran out of class %d cache blocks while class %d kept %d free: "
                            + "%s furiosa_split",
                            chip,
                            klass,
                            other,
                            held[other],
                            "raise" if klass == 0 else "lower",
                        )
        self.least, self.logged = None, now

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        scheduler = cast("VllmScheduler", cast("object", self))
        if isinstance(model_runner_output, Postponed):
            for name in model_runner_output.postponed:
                request = scheduler.requests.get(name)
                if request is None or request.is_finished():
                    continue
                # Only the asynchronous scheduler schedules a step before the one before ends.
                assert request.num_output_placeholders > 0, name
                request.num_computed_tokens -= 1
                request.num_output_placeholders -= 1
        # The step's output arrived: its requests' blocks are written, so they become a prefix
        # before a finished request frees them.
        manager = scheduler.kv_cache_manager
        if isinstance(manager, Manager):
            plain_fn = getattr(self, "plain", None)
            if plain_fn is not None and plain_fn(scheduler_output, model_runner_output):
                return super().update_from_output(
                    scheduler_output, model_runner_output, *args, **kwargs
                )  # pyright: ignore[reportAttributeAccessIssue]
            reqs_get, frontiers_get = scheduler.requests.get, manager.frontiers.get
            cached = manager.cached
            cached_get = cached.get
            rounding = manager.rounding
            if rounding is not None:
                rounded_get = manager.rounded.get
                rows = manager.rows
                taken_get = manager.taken.get
                stale = manager.stale
                running_st = RequestStatus.RUNNING
                advanced = False
                for name in scheduler_output.num_scheduled_tokens:
                    if (frontiers := frontiers_get(name)) and (req := reqs_get(name)) is not None:
                        frontier = frontiers.popleft()
                        cached_val = cached_get(name, -1)
                        if frontier > cached_val:
                            rnd = frontier - (frontier % rounding)
                            if rnd <= rounded_get(name, -1) and not (
                                cached_val < req.num_prompt_tokens <= frontier
                            ):
                                if rows is not None and not (
                                    req.status is running_st
                                    and req.num_computed_tokens >= req.num_prompt_tokens
                                    and req.num_computed_tokens >= len(req._all_token_ids) - 1  # pyright: ignore[reportPrivateUsage]
                                    and taken_get(name) == 1
                                ):
                                    stale.add(name)
                                cached[name] = frontier
                                advanced = True
                            else:
                                manager.cache_blocks(req, frontier)
                if advanced:
                    manager.searched = None
            else:
                for name in scheduler_output.num_scheduled_tokens:
                    if (frontiers := frontiers_get(name)) and (req := reqs_get(name)) is not None:
                        frontier = frontiers.popleft()
                        if frontier > cached_get(name, -1):
                            manager.advance_cached(req, frontier)
        return super().update_from_output(scheduler_output, model_runner_output, *args, **kwargs)  # pyright: ignore[reportAttributeAccessIssue]

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # The step's requests advance their computed tokens here.
        manager = cast("VllmScheduler", cast("object", self)).kv_cache_manager
        if isinstance(manager, Manager):
            manager.settle()
        super()._update_after_schedule(scheduler_output)  # pyright: ignore[reportAttributeAccessIssue]

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # vLLM builds the connector's metadata inside `schedule`, so the step names its mirrors
        # first.
        return super()._build_kv_connector_meta(connector, self.mirrored(scheduler_output))  # pyright: ignore[reportAttributeAccessIssue]

    def mirrored(self, output: SchedulerOutput) -> SchedulerOutput:
        """`output` with its requests' mirrors and the blocks leased as mirrors since the last step,
        when the cache manager leases mirrors; of the blocks it takes anew, it names the stale ones
        to zero."""
        manager = cast("VllmScheduler", cast("object", self)).kv_cache_manager
        if not isinstance(manager, Manager) or isinstance(output, Mirrored):
            return output
        output.__class__ = Mirrored
        mirrored = cast("Mirrored", output)
        mirrored.mirrors = manager.mirrors(output.num_scheduled_tokens)
        mirrored.leased, manager.leased = manager.leased, []
        new = [*(mirrored.new_block_ids_to_zero or ()), *mirrored.leased]
        mirrored.new_block_ids_to_zero = manager.block_pool.free_block_queue.zero(new) or None
        return mirrored
