"""The scheduler's evidence of each step and request, when `furiosa.trace` names a directory:
lines in its `depths.log`, times in seconds of the epoch.

- `first <time> <prompt> <cached> <known> <wait>`: a request's first scheduled rows; `known` is its
  prompt's tokens an earlier request's tokens matched, in units of 128.
- `ledger <time> <prompt> <device> <host> <never> <evicted> <moved> <aligned> <running> <new>
  <request> <source> <kind> <marked> <length> <state>`: the same request's prompt tokens by source
  and by the cause of a recompute (`Ledger`), its request ID, then the request that last held the
  first block the resume lacked: its ID, `handoff` for a prompt the prefill server computed or
  `prompt` for one this server computed, when and through how many tokens the ledger recorded it,
  and its state now (`prefilling`, `decoding`, or how it finished, such as `stopped` or
  `aborted`); `-` for each without one.
- `arrival <wait> <host>`: the line after a ledger line, the same request's wait and the prompt
  tokens the host tier held as it arrived.
- `rows <time> <rows a chip>...`: every 8th step's scheduled rows on each chip.
- `gaps <time> <json>`: every 32nd step, the gaps between a request's output tokens in 1 ms bins,
  then `<time> <waiting> <prompting> <prompt rows left> <running> <rows>`.
- `kv <time> <json>`: every `CENSUS`th step, each group's blocks in use and cached, the blocks
  several requests share, the empty ones, and the free history blocks no finished request can
  resume above (`Chains`).
- `lat <time> <ttft> <tpot ms> <outputs> <prompt>`: a finished request's latencies.

Ledger: at a request's first scheduled rows, `Ledger.first` splits its prompt into the device hit,
the host-tier hit, the tokens an earlier request already held (prompt or reply) that this one
computes again, by cause, and new tokens. Seen tokens are the longest prefix of the prompt, in
steps of `SEEN` positions, that an earlier request's tokens matched. Of the seen tokens not hit,
those past the last aligned position a hit can end at are `aligned`; those past the last position
an earlier request keeps the tails at, vLLM's retention points too, are `never`; the rest go to the
cause of the first block a resume there lacks on the request's owner and on the host tier: the
request that last held it still runs (`running`), the policy dropped it (`never`), another chip
holds it (`moved`), or it left the cache (`evicted`).

Chains: a cached block holds its hash but not its parent's, so `Chains.record` keeps each finishing
request's chain, and `Chains.dead` reads the block pool once and keeps only the chains that can
still resume.
"""

from __future__ import annotations

import json
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple, TypeVar, cast

from vllm.v1.core.kv_cache_utils import get_group_id, make_block_hash_with_group_id

from furiosa_opt_vllm import window
from furiosa_opt_vllm.spread import handed

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

    from furiosa_opt_vllm.spread import Manager

# Positions a step of a seen prefix spans.
SEEN: Final = 32

# Entries each of the ledger's indexes keeps, the oldest leaving first.
ENTRIES: Final = 1 << 20

K = TypeVar("K")
V = TypeVar("V")

# Steps between two census lines, each of which reads every block of the pool.
CENSUS: Final = 4096


class Split(NamedTuple):
    """A request's prompt tokens by source (hit on the device or the host tier, seen but computed
    again by cause, and new), then its request ID."""

    prompt: int
    device: int
    host: int
    never: int
    evicted: int
    moved: int
    aligned: int
    running: int
    new: int
    request: str
    source: str
    kind: str
    marked: str
    length: str
    state: str


class Mark(NamedTuple):
    """The request that last held a step of tokens, when the ledger recorded it, the tokens it held
    then, and whether its prefill server computed its prompt."""

    request: str
    at: float
    length: int
    handed: bool


def put(index: OrderedDict[K, V], key: K, value: V) -> None:
    index[key] = value
    index.move_to_end(key)
    if len(index) > ENTRIES:
        _ = index.popitem(last=False)


@dataclass(slots=True)
class Ledger:
    """The requests the ledger saw, by the hashes of their tokens."""

    # The request that last held each `SEEN`-position step of tokens, by the step's last hash.
    seen: OrderedDict[bytes, Mark] = field(default_factory=OrderedDict)
    # How each finished request ended, by its ID.
    ended: OrderedDict[str, str] = field(default_factory=OrderedDict)
    # The positions an earlier request keeps the tails at, by the hash there.
    kept: OrderedDict[bytes, str] = field(default_factory=OrderedDict)
    # The cache keys of the blocks the policy uncached as a request ended.
    dropped: OrderedDict[bytes, str] = field(default_factory=OrderedDict)
    running: set[str] = field(default_factory=set)
    # Requests whose seen tokens no missing block explains, which `aligned` counts.
    unexplained: int = 0

    def first(self, scheduler: Scheduler, request: Request, tokens: int) -> Split:
        """`request`'s split, at its first scheduled rows, `tokens` of them."""
        manager: Manager = scheduler.kv_cache_manager  # pyright: ignore[reportAssignmentType]
        hashes, hashed = request.block_hashes, manager.exits.hashed
        prompt = request.num_prompt_tokens
        cached = request.num_computed_tokens - tokens
        stats = request.prefill_stats
        host = min(cached, stats.num_external_cached_tokens if stats is not None else 0)
        split = dict.fromkeys(("never", "evicted", "moved", "aligned", "running"), 0)
        known, source = 0, None
        for end in range(SEEN, prompt + 1, SEEN):
            if end // hashed > len(hashes) or hashes[end // hashed - 1] not in self.seen:
                break
            known = end
        if known > cached:
            step = manager.exits.block
            # vLLM's hit leaves the prompt's last token to compute and ends at an aligned position.
            last = min(known, prompt - 1) // step * step
            split["aligned"] = known - max(last, cached)
            resumable = next(
                (
                    position
                    for position in range(last, cached, -step)
                    if hashes[position // hashed - 1] in self.kept
                ),
                None,
            )
            if last > cached:
                split["never"] = last - (cached if resumable is None else resumable)
            if resumable is not None:
                cause, source = self.cause(scheduler, request, resumable)
                split[cause] += resumable - cached
        self.enter(manager, request, prompt)
        self.running.add(request.request_id)
        return Split(
            prompt,
            cached - host,
            host,
            new=prompt - max(known, cached),
            request=request.request_id,
            source="-" if source is None else source.request,
            kind="-" if source is None else "handoff" if source.handed else "prompt",
            marked="-" if source is None else f"{source.at:.3f}",
            length="-" if source is None else str(source.length),
            state="-" if source is None else self.state(scheduler, source.request),
            **split,
        )

    def state(self, scheduler: Scheduler, name: str) -> str:
        """Request `name`'s state now: `prefilling`, `decoding`, how it finished, or `-`."""
        running = scheduler.requests.get(name)
        if running is not None and not running.is_finished():
            return (
                "prefilling"
                if running.num_computed_tokens < running.num_prompt_tokens
                else "decoding"
            )
        return self.ended.get(name, "-")

    def free(self, scheduler: Scheduler, request: Request) -> None:
        """Records `request`, which ends: all its tokens, where it keeps the tails, and the blocks
        the policy uncaches as it ends (`spread.Manager.uncache`)."""
        manager: Manager = scheduler.kv_cache_manager  # pyright: ignore[reportAssignmentType]
        self.running.discard(request.request_id)
        put(self.ended, request.request_id, request.status.name.removeprefix("FINISHED_").lower())
        self.enter(manager, request, len(request.block_hashes) * manager.exits.hashed)
        if getattr(manager, "eviction", "lru") != "resume":
            return
        last = max(manager.positions(request), default=0)
        for single in manager.coordinator.single_type_managers:
            for index, block in enumerate(single.req_to_blocks.get(request.request_id, ())):
                if (
                    index * single.block_size >= last
                    and block.ref_cnt == 1
                    and block.block_hash is not None
                    and not block.is_null
                ):
                    put(self.dropped, block.block_hash, request.request_id)

    def enter(self, manager: Manager, request: Request, end: int) -> None:
        """Records `request`'s tokens up to `end` and the positions it keeps the tails at, vLLM's
        retention points up to `end` among them."""
        hashes, hashed = request.block_hashes, manager.exits.hashed
        end = min(end, len(hashes) * hashed)
        mark = Mark(request.request_id, time.time(), end, handed(request))
        for step in range(SEEN, end + 1, SEEN):
            put(self.seen, hashes[step // hashed - 1], mark)
        interval = manager.coordinator.retention_interval
        # vLLM retains the tails at every boundary for `None`.
        if interval is None:
            interval = manager.exits.block
        retained = range(interval, end + 1, interval) if interval else ()
        for position in (*manager.positions(request), *retained):
            if position // hashed <= len(hashes):
                put(self.kept, hashes[position // hashed - 1], request.request_id)

    def arrived(self, scheduler: Scheduler, request: Request) -> int:
        """`request`'s prompt tokens the host tier holds as it arrives: the longest history its
        chunks hold (the disk tier aside). The read changes no recency."""
        manager: Manager = scheduler.kv_cache_manager  # pyright: ignore[reportAssignmentType]
        host = getattr(scheduler.connector, "connector_scheduler", None)
        tier = None if host is None else getattr(host.manager, "primary_tier", host.manager)
        policy = None if tier is None else getattr(tier, "_policy", None)
        if policy is None:
            return 0
        hashes, hashed = request.block_hashes, manager.exits.hashed
        chunks = {
            config.group_idx: config.tokens_per_chunk for config in host.config.kv_group_configs
        }
        ends = []
        for group, single in enumerate(manager.coordinator.single_type_managers):
            tokens = chunks.get(group)
            if (
                not tokens
                or not type(single).prefix_cacheable(single.manager_config)
                or isinstance(single, window.Manager)
            ):
                continue
            end = 0
            while (end + tokens) // hashed <= len(hashes):
                key = make_block_hash_with_group_id(hashes[(end + tokens) // hashed - 1], group)
                chunk = policy.get(key)
                if chunk is None or chunk.ref_cnt < 0:
                    break
                end += tokens
            ends.append(end)
        return min(ends, default=0)

    def cause(
        self, scheduler: Scheduler, request: Request, position: int
    ) -> tuple[str, Mark | None]:
        """Why `request` did not resume at `position`: the cause of the first block a resume
        there reads that neither its owner nor the host tier holds, and the request that last held
        that block's tokens."""
        manager: Manager = scheduler.kv_cache_manager  # pyright: ignore[reportAssignmentType]
        hashes, hashed = request.block_hashes, manager.exits.hashed
        pool = manager.block_pool
        queue = pool.free_block_queue
        owner = manager.owners.get(request.request_id)
        cached = pool.cached_block_hash_to_block._cache  # pyright: ignore[reportPrivateUsage]
        host = getattr(scheduler.connector, "connector_scheduler", None)
        chunks = (
            {}
            if host is None
            else {
                config.group_idx: config.tokens_per_chunk for config in host.config.kv_group_configs
            }
        )
        tier = None if host is None else getattr(host.manager, "primary_tier", host.manager)
        policy = None if tier is None else tier._policy  # pyright: ignore[reportPrivateUsage]
        history, tails = [], []
        for group, single in enumerate(manager.coordinator.single_type_managers):
            if not type(single).prefix_cacheable(single.manager_config):
                continue
            size = single.block_size
            if isinstance(single, window.Manager):
                # vLLM's contiguous blocks a hit of a sliding window needs before its boundary.
                need = -(-(single.manager_config.params.sliding_window - 1) // size)
                tails += [
                    (group, size, index)
                    for index in range(max(0, position // size - need), position // size)
                ]
            else:
                history += [(group, size, index) for index in range(position // size)]
        for group, size, index in sorted(history, key=lambda entry: entry[2] * entry[1]) + tails:
            end = (index + 1) * size
            key = make_block_hash_with_group_id(hashes[end // hashed - 1], group)
            found = cached.get(key)
            dup_ids = getattr(pool.cached_block_hash_to_block, "_dup_ids", {})
            if isinstance(found, int):
                ids = dup_ids.get(key)
                blocks = [pool.blocks[bid] for bid in ids] if ids else [pool.blocks[found]]
            else:
                blocks = (
                    list(found.values())
                    if isinstance(found, dict)
                    else []
                    if found is None
                    else [found]
                )
            chips = {queue.chip(block) for block in blocks}
            if owner in chips:
                continue
            tokens = chunks.get(group)
            if policy is not None and tokens:
                last = -(-end // tokens) * tokens
                chunk = (
                    policy.get(make_block_hash_with_group_id(hashes[last // hashed - 1], group))
                    if last // hashed <= len(hashes)
                    else None
                )
                if chunk is not None and chunk.ref_cnt >= 0:
                    continue
            step = -(-end // SEEN) * SEEN
            holder = (
                self.seen.get(hashes[step // hashed - 1]) if step // hashed <= len(hashes) else None
            )
            # A request still running caches a block once a step's output computed it.
            if (
                holder is not None
                and holder.request in self.running
                and manager.cached.get(holder.request, -1) < end
            ):
                return "running", holder
            if key in self.dropped:
                return "never", holder
            return "moved" if chips else "evicted", holder
        self.unexplained += 1
        return "aligned", None


@dataclass(slots=True)
class Chain:
    """A finished request's owner chip, its history blocks' cache keys by the position each ends
    at, and each position whose tails it keeps with the cache keys of those tails."""

    owner: int
    history: list[tuple[int, bytes]]
    points: list[tuple[int, list[bytes]]]


@dataclass(slots=True)
class Chains:
    """The chains of the finished requests that can still resume from the device."""

    chains: dict[str, Chain] = field(default_factory=dict)

    def record(self, manager: Manager, request: Request) -> None:
        """Keeps `request`'s chain; reads `manager` (`spread.Manager`) and writes nothing there."""
        owner = manager.owners.get(request.request_id)
        positions = sorted(manager.positions(request), reverse=True)
        if owner is None or not positions:
            return
        hashes, hashed = request.block_hashes, manager.exits.hashed

        def key(group: int, size: int, index: int) -> bytes | None:
            at = (index + 1) * size // hashed - 1
            return make_block_hash_with_group_id(hashes[at], group) if at < len(hashes) else None

        history: list[tuple[int, bytes]] = []
        tails: dict[int, list[bytes | None]] = {position: [] for position in positions}
        for group, single in enumerate(manager.coordinator.single_type_managers):
            if not type(single).prefix_cacheable(single.manager_config):
                continue
            size = single.block_size
            if isinstance(single, window.Manager):
                # vLLM's contiguous blocks a hit of a sliding window needs before its boundary.
                need = -(-(single.manager_config.params.sliding_window - 1) // size)
                for position in positions:
                    tails[position] += [
                        key(group, size, index)
                        for index in range(max(0, position // size - need), position // size)
                    ]
            else:
                for index in range(positions[0] // size):
                    found = key(group, size, index)
                    if found is not None:
                        history.append(((index + 1) * size, found))
        history.sort(key=lambda entry: entry[0])
        points = [
            (position, [found for found in keys if found is not None])
            for position, keys in tails.items()
            if None not in keys
        ]
        self.chains[request.request_id] = Chain(owner, history, points)

    def dead(self, manager: Manager) -> tuple[int, int]:
        """The free cached history blocks below no position a recorded chain still resumes at, and
        all free cached history blocks; drops the chains that resume nowhere."""
        queue = manager.block_pool.free_block_queue
        managers = manager.coordinator.single_type_managers
        groups = {
            group
            for group, single in enumerate(managers)
            if type(single).prefix_cacheable(single.manager_config)
            and not isinstance(single, window.Manager)
        }
        cached: set[tuple[int, bytes]] = set()
        free: list[tuple[int, bytes]] = []
        for block in manager.block_pool.blocks:
            found = block.block_hash
            if found is None or block.is_null:
                continue
            entry = (queue.chip(block), found)
            cached.add(entry)
            if block.ref_cnt == 0 and get_group_id(found) in groups:
                free.append(entry)
        live: set[tuple[int, bytes]] = set()
        for name, chain in list(self.chains.items()):
            # A resume at a position reads every history block that ends at or before it.
            missing = next(
                (end for end, found in chain.history if (chain.owner, found) not in cached),
                math.inf,
            )
            top = next(
                (
                    position
                    for position, keys in chain.points
                    if position < missing and all((chain.owner, found) in cached for found in keys)
                ),
                None,
            )
            if top is None:
                del self.chains[name]
                continue
            live.update((chain.owner, found) for end, found in chain.history if end <= top)
        return sum(entry not in live for entry in free), len(free)


class Evidence:
    """The `depths.log` of a trace directory, as the module says; its scheduler closes it."""

    def __init__(self, directory: Path, hash_block_size: int) -> None:
        self.file = (directory / "depths.log").open("a")
        self.steps = 0
        self.started: set[str] = set()
        # Every 128 tokens' prefix hash of the finished requests, for a prompt's known tokens.
        self.stride = max(1, 128 // hash_block_size)
        self.hashed = hash_block_size
        self.seen: set[object] = set()
        self.chains = Chains()
        self.ledger = Ledger()
        # Each waiting request's arrival time and the tokens the host tier held then.
        self.arrivals: dict[str, tuple[float, int]] = {}
        # Each running request's output count, first token time and last token time.
        self.tokens: dict[str, tuple[int, float | None, float | None]] = {}
        # Gaps between a request's output tokens in 1 ms bins; the last bin holds every longer gap.
        self.gaps = [0] * 2001

    @classmethod
    def open(cls, directory: Path | None, hash_block_size: int) -> Evidence | None:
        """The evidence of `directory`, `None` without one."""
        return None if directory is None else cls(directory, hash_block_size)

    def close(self) -> None:
        self.file.close()

    def write(self, *fields: object) -> None:
        print(*fields, file=self.file)

    def known(self, request: Request) -> int:
        """The request's prompt tokens an earlier request's tokens matched, in units of 128."""
        blocks = 0
        for block in request.block_hashes[self.stride - 1 :: self.stride]:
            if block not in self.seen:
                break
            blocks += 1
        return blocks * self.stride * self.hashed

    def arrived(self, scheduler: Scheduler, request: Request) -> None:
        self.arrivals[request.request_id] = (time.time(), self.ledger.arrived(scheduler, request))

    def scheduled(self, scheduler: Scheduler, output: SchedulerOutput) -> None:
        """Writes the step's first-rows lines and, at their cadence, its rows, gaps and census."""
        self.steps += 1
        now = time.time()
        for name, tokens in output.num_scheduled_tokens.items():
            if name in self.started:
                continue
            self.started.add(name)
            request = scheduler.requests[name]
            cached = request.num_computed_tokens - tokens
            wait = f"{now - request.arrival_time:.3f}"
            self.write(
                "first", f"{now:.3f}", request.num_prompt_tokens, cached, self.known(request), wait
            )
            self.write("ledger", f"{now:.3f}", *self.ledger.first(scheduler, request, tokens))
            arrived = self.arrivals.pop(name, None)
            if arrived is not None:
                at, host = arrived
                self.write("arrival", f"{now - at:.3f}", host)
        manager = scheduler.kv_cache_manager
        rows = sum(output.num_scheduled_tokens.values())
        if self.steps % CENSUS == 0:
            self.census(scheduler)
        if self.steps % 8 == 0:
            owners = cast("Manager", manager).owners
            chips = [0] * len(cast("Manager", manager).block_pool.free_block_queue.queues)
            for name, tokens in output.num_scheduled_tokens.items():
                if name in owners:
                    chips[owners[name]] += tokens
            self.write("rows", f"{now:.3f}", *chips)
        if self.steps % 32 == 0:
            self.write(
                "gaps", f"{now:.3f}", json.dumps({ms: n for ms, n in enumerate(self.gaps) if n})
            )
            prompts = [r.num_prompt_tokens - r.num_computed_tokens for r in scheduler.running]
            prompts = [left for left in prompts if left > 0]
            self.write(
                f"{now:.3f}",
                len(scheduler.waiting),
                len(prompts),
                sum(prompts),
                len(scheduler.running),
                rows,
            )
            self.file.flush()

    def updated(self, scheduler: Scheduler, output: SchedulerOutput) -> None:
        now = time.time()
        for name in output.num_scheduled_tokens:
            if (request := scheduler.requests.get(name)) is not None:
                self.tick(name, request.num_output_tokens, now)

    def tick(self, name: str, count: int, now: float) -> None:
        """Records the output tokens request `name` gained since the last tick, `count` now."""
        seen, first, last = self.tokens.get(name, (0, None, None))
        if count <= seen:
            return
        if first is None:
            first = now
        elif last is not None:
            self.gaps[min(int((now - last) * 1000), len(self.gaps) - 1)] += count - seen
        self.tokens[name] = (count, first, now)

    def freed(self, scheduler: Scheduler, request: Request) -> None:
        """Records a finishing request before the cache manager frees it, and its latencies."""
        name = request.request_id
        self.started.discard(name)
        self.arrivals.pop(name, None)
        self.seen.update(request.block_hashes[self.stride - 1 :: self.stride])
        manager = cast("Manager", scheduler.kv_cache_manager)
        self.chains.record(manager, request)
        self.ledger.free(scheduler, request)
        # The last token lands in the step that frees the request, before the output's tick.
        now = time.time()
        self.tick(name, request.num_output_tokens, now)
        count, first, last = self.tokens.pop(name, (0, None, None))
        if first is not None and last is not None:
            tpot = f"{(last - first) * 1000 / (count - 1):.1f}" if count > 1 else "-"
            ttft = f"{first - request.arrival_time:.3f}"
            self.write("lat", f"{now:.3f}", ttft, tpot, count, request.num_prompt_tokens)

    def census(self, scheduler: Scheduler) -> None:
        """Writes each group's blocks in use and cached, the blocks several requests share, the
        empty ones and the dead history."""
        manager = cast("Manager", scheduler.kv_cache_manager)
        groups = manager.coordinator.single_type_managers
        used = [
            sum(not block.is_null for blocks in group.req_to_blocks.values() for block in blocks)
            for group in groups
        ]
        cached, held, shared, empty = [0] * len(groups), 0, 0, 0
        for block in manager.block_pool.blocks:
            if block.ref_cnt:
                held += 1
                shared += block.ref_cnt > 1
            elif block.block_hash is None:
                empty += 1
            else:
                cached[get_group_id(block.block_hash)] += 1
        specs = [
            (
                group.manager_cls.__name__,
                group.block_size,
                getattr(group.manager_config.params, "sliding_window", None),
            )
            for group in groups
        ]
        unusable, history = self.chains.dead(manager)
        census = {
            "specs": specs,
            "used": used,
            "cached": cached,
            "held": held,
            "shared": shared,
            "empty": empty,
            "running": len(scheduler.running),
            "dead": unusable,
            "history": history,
        }
        self.write("kv", f"{time.time():.3f}", json.dumps(census))
        self.file.flush()
