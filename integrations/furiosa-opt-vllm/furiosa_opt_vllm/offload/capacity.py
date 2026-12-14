"""Optional, aggregate-only experiment on two capacities of the shared P file owner.

File publication, use, host residency, reader pins and request arrival order remain the observed
stream. The observer never requests a promotion, changes a victim, or reads a physical file.
"""

from __future__ import annotations

import json
import time
from collections import Counter, OrderedDict
from functools import lru_cache
from pathlib import Path

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.kv_offload.base import LookupResult

from furiosa_opt_vllm.offload.disk import Disk


class Owner:
    """A bounded copy of stock's two eviction lists, on the observed host and reader pins."""

    def __init__(self, disk, capacity, adoption_slack):
        self.room = capacity // disk.host.block
        self.limit = self.room + adoption_slack // disk.host.block
        self.holds = disk.holds
        self.reading = disk.reading
        self.present = set()
        self.pending = set()
        self.below = set()
        self.candidates = (OrderedDict(), OrderedDict())
        self.peak = 0
        self.over_limit = False
        self.evictions = 0
        self.refused = 0

    def revisit(self, key):
        if key in self.present:
            self.candidates[0 if key in self.below else 1][key] = None

    def touched(self, key):
        group = self.candidates[0 if key in self.below else 1]
        if key in group:
            group.move_to_end(key)

    def forget(self, key):
        self.candidates[0 if key in self.below else 1].pop(key, None)
        self.below.discard(key)
        self.present.discard(key)
        self.pending.discard(key)

    def offered(self, key):
        if key in self.present:
            self.touched(key)
            return
        if key in self.pending:
            return
        while len(self.present) + len(self.pending) >= self.room:
            # This is the actual production eviction function. Its fast path only accesses
            # candidates, reading, and holds. The constructor requires the same path on stock.
            victim = Disk._victim(self)
            if victim is None:
                self.refused += 1
                return
            self.forget(victim)
            self.evictions += 1
        self.pending.add(key)

    def publish(self, key, external):
        if key in self.present or not external and key not in self.pending:
            return
        if external and len(self.present) + len(self.pending) >= self.limit:
            self.over_limit = True
            return
        self.pending.discard(key)
        self.present.add(key)
        self.revisit(key)
        self.peak = max(self.peak, len(self.present))

    def rank(self, key):
        if key in self.present and key not in self.below:
            self.below.add(key)
            self.candidates[1].pop(key, None)
            self.revisit(key)


class Markers:
    """Only a positional group's record lengths and committed version enter its key suffix."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.first = lru_cache(maxsize=2048)(self.first)
        self.suffixes = lru_cache(maxsize=128)(self.suffixes)

    def __getitem__(self, index):
        return b""

    def first(self, boundary):
        from vllm.v1.kv_offload.base import make_offload_key

        from furiosa_opt_vllm.offload.scheduler import PARTIAL, VERSION, Partial

        s = self.scheduler
        partial = Partial.of(
            boundary,
            s.specs,
            s.config.tokens_per_hash,
            s.config.alignment_tokens,
            end=True,
        )
        if partial is None:
            return (), ()
        lengths = tuple(map(len, partial.blocks))
        # Stock places lists the offloaded group first on its host, followed by rider groups.
        candidates = (
            s.offloaded[s.host],
            *(i for i in range(len(lengths)) if i not in s.offloaded),
        )
        owner = next(i for i in candidates if lengths[i])
        flag = PARTIAL | owner << 8
        plain = make_offload_key(b"", flag)
        markers = (
            (plain, make_offload_key(b"", flag | VERSION))
            if owner in partial.versioned
            else (plain,)
        )
        return markers, (lengths, partial.versioned)

    def suffixes(self, shape):
        from furiosa_opt_vllm.offload.scheduler import Partial

        lengths, versioned = shape
        # place, counted inside this group's record, is the stable key coordinate. Absolute
        # block indices belong only to the physical transfer and never occur in the key.
        partial = Partial(0, 0, tuple(range(n) for n in lengths), versioned)
        s = self.scheduler
        return tuple(
            tuple(
                key
                for items in partial.places(self, s.offloaded, s.host, version)
                for key, _, _ in items
            )
            for version in (0, 1)
        )


class Prefix:
    """Upstream's full/sliding/align convergence over read-only membership in the host and disk."""

    _sliding_window_lookup = OffloadingConnectorScheduler._sliding_window_lookup
    _chunks_being_loaded = frozenset()

    def __init__(self, scheduler, file_keys, primary, markers, validation=None):
        self.scheduler = scheduler
        self.file_keys = file_keys
        self.validation = validation
        self.checked = 0
        self.disagreements = 0
        self.markers = markers
        self.host = primary._policy.chunks
        self.config = scheduler.config
        self._sliding_window_groups = scheduler._sliding_window_groups
        self._lookup_groups = scheduler._lookup_groups
        self._mamba_align_size = scheduler._mamba_align_size
        self.manager = self

    def has(self, key):
        chunk = self.host.get(key)
        present = key in self.file_keys
        if self.validation is not None:
            self.checked += 1
            self.disagreements += present != (key in self.validation)
        return present or chunk is not None and chunk.ref_cnt >= 0

    def lookup(self, key, req_context):
        return LookupResult.HIT if self.has(key) else LookupResult.MISS

    def _maximal_prefix_lookup(self, keys, *unused):
        for i, key in enumerate(keys):
            if not self.has(key):
                return i
        return len(keys)

    def partial(self, request, end, target):
        from furiosa_opt_vllm.offload.scheduler import last

        scheduler = self.scheduler
        if not scheduler.partial_resume or end >= target:
            return end
        hashed = self.config.tokens_per_hash
        aligned = self.config.alignment_tokens
        hashes = request.block_hashes
        top = min(
            end // aligned * aligned + aligned - hashed,
            len(hashes) * hashed,
            last(request.num_prompt_tokens, hashed),
        )
        for at in range(top, end, -hashed):
            first, shape = self.markers.first(at)
            if not first:
                continue
            anchor = hashes[at // hashed - 1]
            if scheduler.anchors.get(anchor) != at and not any(
                self.has(anchor + marker) for marker in first
            ):
                continue
            if any(
                all(self.has(anchor + suffix) for suffix in keys)
                for keys in self.markers.suffixes(shape)
            ):
                return at
            break
        return end

    def depth(self, state, maximum):
        local = state.num_locally_computed_tokens
        add = OffloadingConnectorScheduler._lookup_complete_chunks(self, state, maximum)
        assert add is not None
        end = local + add
        aligned = self.config.alignment_tokens
        req = state.req
        if (
            aligned
            and maximum is None
            and state.max_load_tokens is None
            and req.num_tokens == req.num_prompt_tokens
        ):
            target = (req.num_prompt_tokens - 1) // aligned * aligned
            return self.partial(req, end, target)
        return end


class Capacity:
    """Count each request once when it enters compute; failed/abandoned snapshots expire."""

    def __init__(self, scheduler, disk, primary, config):
        self.scheduler = scheduler
        self.disk = disk
        caps = tuple(config["capacity_bytes"])
        if len(caps) != 2 or not (0 < caps[0] < caps[1]) or disk.capacity not in caps:
            raise ValueError(
                "prefix capacity experiment requires two ordered caps including the actual P cap"
            )
        if not (
            disk.shared
            and disk.owns
            and disk.whole
            and disk.candidates is not None
            and scheduler.partial_store
            and not scheduler.partial_load
            and not scheduler.config.supports_partial_tail
        ):
            raise ValueError(
                "prefix capacity experiment requires the S14 P shared whole-prefix LRU owner"
            )
        self.capacities = caps
        self.actual_idx = caps.index(disk.capacity)
        self.owners = tuple(Owner(disk, cap, config["adoption_slack_bytes"]) for cap in caps)
        if any(owner.room < 1 or owner.limit < owner.room for owner in self.owners):
            raise ValueError("prefix capacity experiment requires finite positive slot budgets")
        markers = Markers(scheduler)
        self.prefix = tuple(
            Prefix(scheduler, owner.present, primary, markers) for owner in self.owners
        )
        self.physical = Prefix(
            scheduler, disk.own, primary, markers, self.owners[self.actual_idx].present
        )
        self.active = {}
        self.max_active = int(config["max_requests"])
        if self.max_active < 1:
            raise ValueError("max_requests must be positive")
        self.counters = Counter()
        self.report = config.get("report")
        self.next_report = time.monotonic() + 10
        self.started_writes = set()
        self.seconds = {}
        self.disabled = False
        self.sink = None if self.report is None else Path(self.report).open("x", buffering=1)
        disk.capacity_probe = self
        if not primary.watch_removals(self.revisit):
            raise ValueError("capacity experiment requires the stock host removal callback")

    def revisit(self, key):
        for owner in self.owners:
            owner.revisit(key)

    def offer(self, key):
        self.started_writes.add(key)
        for owner in self.owners:
            owner.offered(key)

    def touch(self, key):
        for owner in self.owners:
            owner.touched(key)

    def held(self, key):
        external = key not in self.started_writes
        self.started_writes.discard(key)
        self.counters["adopted" if external else "confirmed_publications"] += 1
        for owner in self.owners:
            owner.publish(key, external)
            if owner.over_limit:
                self.disabled = True

    def rank(self, key):
        for owner in self.owners:
            owner.rank(key)

    def failure(self, key, store):
        self.counters["failed_store" if store else "failed_read"] += 1
        if store:
            self.started_writes.discard(key)
            for owner in self.owners:
                owner.pending.discard(key)
        else:
            for owner in self.owners:
                owner.forget(key)

    def dropped(self, key):
        if key in self.started_writes:
            self.started_writes.remove(key)
            self.counters["cancelled_publications"] += 1
            for owner in self.owners:
                owner.pending.discard(key)

    def predict(self, state, maximum):
        name = state.req.request_id
        if self.disabled or name in self.active:
            return
        if len(self.active) >= self.max_active:
            self.counters["request_bound_drops"] += 1
            return
        if len(self.disk.own) != len(self.owners[self.actual_idx].present):
            self.counters["occupancy_size_mismatches"] += 1
        start = time.thread_time_ns()
        self.physical.checked = self.physical.disagreements = 0
        try:
            physical = self.physical.depth(state, maximum)
            measured = [0, 0]
            # Identical memberships on all branches traversed by a deterministic reader imply
            # the identical answer. Re-run a divergent control so its error is reported exactly.
            measured[self.actual_idx] = (
                self.prefix[self.actual_idx].depth(state, maximum)
                if self.physical.disagreements
                else physical
            )
            other = 1 - self.actual_idx
            measured[other] = self.prefix[other].depth(state, maximum)
        except (
            ArithmeticError,
            AssertionError,
            IndexError,
            KeyError,
            RuntimeError,
            ValueError,
        ):
            self.disabled = True
            self.counters["disabled_on_unknown_lookup"] += 1
            return
        self.counters["physical_file_membership_checks"] += self.physical.checked
        self.counters["physical_file_membership_disagreements"] += self.physical.disagreements
        self.active[name] = (*measured, physical, state.req.num_prompt_tokens)
        self.counters["snapshot_cpu_ns"] += time.thread_time_ns() - start
        self.counters["snapshots"] += 1

    def first_second(self, length, observed, small, large, valid, unknown=False):
        if self.sink is None:
            return
        # On an unverified first at physical cap 450 its actual prefix is known; the
        # hypothetical 165 prefix could lie anywhere in [0, length]. Swap roles at 165.
        if valid:
            low = high = large - small
        elif self.actual_idx == 1:
            low, high = observed - length, observed
        else:
            low, high = -observed, length - observed
        second = int(time.time())
        cell = self.seconds.setdefault(second, [0] * 11)
        for i, n in enumerate(
            (
                1,
                int(valid),
                length,
                observed,
                small,
                large,
                large - small if valid else 0,
                low,
                high,
                int(unknown),
                int(not valid),
            )
        ):
            cell[i] += n

    def scheduled(self, output):
        count = self.counters
        for request in output.scheduled_new_reqs:
            sample = self.active.pop(request.req_id, None)
            if sample is None:
                count["unobserved_first"] += 1
                state = self.scheduler._req_status.get(request.req_id)
                length = state.req.num_prompt_tokens if state is not None else 0
                self.first_second(length, request.num_computed_tokens, 0, 0, False, state is None)
                continue
            a, b, real, length = sample
            observed = request.num_computed_tokens
            count["firsts"] += 1
            count["prompt_rows"] += length
            count["actual_resumed"] += observed
            count["physical_snapshot_resumed"] += real
            count["small_resumed"] += a
            count["large_resumed"] += b
            count["small_improved_requests"] += a > b
            count["large_improved_requests"] += b > a
            replay = (a, b)[self.actual_idx]
            count["stock_replay_disagreements"] += replay != real
            count["stock_vs_schedule_disagreements"] += real != observed
            count["stock_vs_schedule_absolute_rows"] += abs(real - observed)
            valid = real == observed and replay == real
            if valid:
                count["validated_firsts"] += 1
                count["validated_rows_delta"] += b - a
            else:
                count["unvalidated_rows_delta"] += b - a
            self.first_second(length, observed, a, b, valid)
        for name in output.finished_req_ids:
            if self.active.pop(name, None) is not None:
                count["finished_before_first"] += 1
        if self.sink is not None and time.monotonic() >= self.next_report:
            self.write()
            self.next_report = time.monotonic() + 10

    def snapshot(self):
        return {
            "unix": time.time(),
            "slot_bytes": self.disk.host.block,
            "caps": self.capacities,
            "physical": self.disk.capacity,
            "disabled": self.disabled,
            "requests_pending": len(self.active),
            "file_writes_pending": len(self.started_writes),
            "physical_files": len(self.disk.own),
            "virtual": [
                {
                    "files": len(owner.present),
                    "writing": len(owner.pending),
                    "high_water": owner.peak,
                    "evictions": owner.evictions,
                    "refused": owner.refused,
                    "hard_slots": owner.limit,
                }
                for owner in self.owners
            ],
            "counters": dict(self.counters),
        }

    def write(self, *, closing=False):
        if self.sink is not None:
            now = int(time.time())
            closed = {s: totals for s, totals in self.seconds.items() if s < now or closing}
            record = self.snapshot()
            record["closed_second_fields"] = (
                "firsts",
                "validated",
                "prompt",
                "actual",
                "small",
                "large",
                "validated_delta",
                "possible_delta_low",
                "possible_delta_high",
                "unknown_length",
                "unvalidated",
            )
            record["closed_seconds"] = closed
            try:
                self.sink.write(json.dumps(record, separators=(",", ":")) + "\n")
                for second in closed:
                    del self.seconds[second]
            except OSError:
                self.sink.close()
                self.sink = None
                self.seconds.clear()
                self.counters["report_errors"] += 1

    def close(self):
        self.write(closing=True)
        if self.sink is not None:
            self.sink.close()
