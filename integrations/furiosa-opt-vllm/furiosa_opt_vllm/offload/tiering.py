"""vLLM's tiering manager over the host tier and the disk tiers.

It answers a prefix scan at once: a run of chunks only a disk tier holds is promoted by one
host-tier allocation, with the results, slots and effects of one allocation a chunk, and the scan's
lookups reach vLLM's tiering metrics as one `on_lookup` a lookup leaves them.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from time import monotonic
from typing import TYPE_CHECKING, cast, final

from typing_extensions import override
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.base import TieringOffloadingMetrics as Names
from vllm.v1.kv_offload.tiering.manager import PendingPromotion, TieringOffloadingManager
from vllm.v1.kv_offload.tiering.metrics import (
    TieringMetricsTracker,
    TierLabel,
    _RequestMetricsState,  # pyright: ignore[reportPrivateUsage]
)

from furiosa_opt_vllm.offload.disk import Disk
from furiosa_opt_vllm.offload.eviction import LRU
from furiosa_opt_vllm.offload.primary import Primary
from furiosa_opt_vllm.offload.trace import Trace

if TYPE_CHECKING:
    from pathlib import Path

    from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager
    from vllm.v1.kv_offload.tiering.manager import JobMetadata

HIT, PENDING, RETRY, MISS = (
    LookupResult.HIT,
    LookupResult.HIT_PENDING,
    LookupResult.RETRY,
    LookupResult.MISS,
)


Lookups = list[tuple[TierLabel, LookupResult, float]]


@final
class Record:
    """vLLM's tiering metrics `on_lookup` calls of a scan's lookups, made together: the same
    observed lookups, counter sums, histogram samples and first insertions. A lookup's counters
    and samples wait while their entries exist; `flush` adds them."""

    def __init__(self, metrics: TieringMetricsTracker, req_context: ReqContext) -> None:
        self.metrics = metrics
        self.req_context = req_context
        self.started = False
        self.lookups: dict[TierLabel, dict[OffloadKey, float | None]] | None = None
        # (label, hit, delayed) whose counter and histogram entries exist.
        self.ready: set[tuple[TierLabel, bool, bool]] = set()
        # label -> ([queries, hits], sync delays, async delays) not yet added.
        self.waiting: dict[TierLabel, tuple[list[int], list[float], list[float]]] = {}

    def __call__(
        self, key: OffloadKey, label: TierLabel, result: LookupResult, took: float
    ) -> None:
        if not self.started:
            self.started = True
            states = self.metrics._request_states  # pyright: ignore[reportPrivateUsage]
            state = states.get(self.req_context.req_id)
            if state is None:
                state = states[self.req_context.req_id] = _RequestMetricsState()
            self.lookups = state.observed_lookups
        lookups = self.lookups
        if lookups is None or result is PENDING:
            return
        observed = lookups.setdefault(label, {})
        if result is RETRY:
            _ = observed.setdefault(key, monotonic() - took)
            return
        start = observed.get(key)
        if key in observed and start is None:
            return
        observed[key] = None
        hit = result is HIT
        delayed = start is not None
        if (label, hit, delayed) not in self.ready and not self.present(label, hit, delayed):
            self.flush()
            self.metrics._observe_resolved_lookup(label, result, took, start)  # pyright: ignore[reportPrivateUsage]
            self.ready.add((label, hit, delayed))
            return
        counts, sync, delays = self.waiting.setdefault(label, ([0, 0], [], []))
        counts[0] += 1
        counts[1] += hit
        sync.append(took)
        if start is not None:
            delays.append(monotonic() - start)

    def present(self, label: TierLabel, hit: bool, delayed: bool) -> bool:
        values = self.metrics._stats._values  # pyright: ignore[reportPrivateUsage]
        found = (
            label in values.get(Names.CHUNK_QUERIES, ())
            and (not hit or label in values.get(Names.CHUNK_HITS, ()))
            and label in values.get(Names.LOOKUP_SYNC_DELAY, ())
            and (not delayed or label in values.get(Names.LOOKUP_ASYNC_DELAY, ()))
        )
        if found:
            self.ready.add((label, hit, delayed))
        return found

    def flush(self) -> None:
        stats = self.metrics._stats  # pyright: ignore[reportPrivateUsage]
        values = stats._values  # pyright: ignore[reportPrivateUsage]
        for label, ((queries, hits), sync, delays) in self.waiting.items():
            stats.increase_counter(Names.CHUNK_QUERIES, queries, label)
            if hits:
                stats.increase_counter(Names.CHUNK_HITS, hits, label)
            cast("list[float]", values[Names.LOOKUP_SYNC_DELAY][label]).extend(sync)
            if delays:
                cast("list[float]", values[Names.LOOKUP_ASYNC_DELAY][label]).extend(delays)
        self.waiting.clear()


@final
class Tiering(TieringOffloadingManager):
    """vLLM's tiering manager, whose prefix lookups promote each run of chunks only a secondary
    tier holds with one host-tier allocation, and whose stores skip the host copy of a chunk a
    whole-prefix tier already holds, and whose shared tiers start each new chunk's file once its
    device-to-host copy ends."""

    def __init__(
        self,
        primary_tier: Primary,
        secondary_tiers: list[SecondaryTierManager] | None = None,
        trace: Path | None = None,
    ) -> None:
        super().__init__(primary_tier, secondary_tiers)
        self.trace = Trace.open(trace)
        for tier in self.secondary_tiers:
            if (
                isinstance(tier, Disk)
                and tier.shared
                and tier.owns
                and isinstance(primary_tier, Primary)
            ):
                if primary_tier.watch_removals(tier.revisit):
                    tier.start_candidates()

    @override
    def shutdown(self) -> None:
        super().shutdown()
        if self.trace is not None:
            self.trace.close()

    @override
    def _flush_pending_promotions(self) -> None:
        if self.trace is not None:
            for pending in self._pending_load_submissions.values():
                for entry in pending.values():
                    self.trace("promote", entry.req_context.req_id, len(entry.keys))
        super()._flush_pending_promotions()

    @override
    def _complete_promotion(self, job_metadata: JobMetadata, completed_job: JobResult) -> None:
        if self.trace is not None:
            request = job_metadata.transfer_job.req_context.req_id
            self.trace("promoted", request, int(completed_job.success))
        super()._complete_promotion(job_metadata, completed_job)

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger = StoreTrigger.ON_COMPUTE,
    ) -> PrepareStoreOutput | None:
        """vLLM's `prepare_store` of the chunks a whole-prefix tier lacks, the others refreshed
        there: a chunk the tier holds and the host tier does not takes no host slot or copy. A
        shared tier starts the file of each chunk the host tier takes (`Disk.early`)."""
        whole = next(
            (tier for tier in self.secondary_tiers if isinstance(tier, Disk) and tier.whole), None
        )
        if whole is not None:
            holds = self.primary_tier.holds
            kept = [key for key in keys if not holds(key) and whole.has(key)]
            if kept:
                whole.refresh(kept)
                skipped = set(kept)
                keys = [key for key in keys if key not in skipped]
        result = super().prepare_store(keys, req_context, trigger=trigger)
        if result is None:
            # The host tier refused the store: no tier writes `keys`.
            for tier in self.secondary_tiers:
                if isinstance(tier, Disk) and tier.shared:
                    for key in keys:
                        tier.note("skip-host", key, req_context)
        if result is not None and result.keys_to_store:
            slots = cast("CPULoadStoreSpec", result.store_spec).chunk_ids.tolist()
            for tier in self.secondary_tiers:
                if isinstance(tier, Disk) and tier.shared:
                    tier.early(list(result.keys_to_store), slots, req_context)
        return result

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger = StoreTrigger.ON_COMPUTE,
        success: bool = True,
    ) -> None:
        """vLLM's `complete_store`; a shared tier then ends the early stores its cascade left."""
        super().complete_store(keys, req_context, trigger=trigger, success=success)
        for tier in self.secondary_tiers:
            if isinstance(tier, Disk) and tier.shared:
                tier.settle(keys, success)

    def lookup_prefix(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> list[LookupResult]:
        """What `lookup` returns for each of `keys` in turn, up to and including the first miss,
        with the same effects. The secondary tiers' lookups must not read the host tier."""
        primary = self.primary_tier
        assert isinstance(primary, Primary)
        results: list[LookupResult] = []
        if primary.counts is not None or not keys:
            for key in keys:
                results.append(self.lookup(key, req_context))
                if results[-1] is MISS:
                    break
            return results
        self._maybe_process_finished_jobs()
        metrics = self._metrics
        label = metrics.primary_tier_label
        tiers = [
            (index, tier, metrics.tier_label(index))
            for index, tier in enumerate(self.secondary_tiers)
            if req_context.load_tier_filter.allows(tier.medium, tier.locality)
        ]
        policy = primary._policy  # pyright: ignore[reportPrivateUsage]
        get = policy.chunks.get if isinstance(policy, LRU) else policy.get
        record = Record(metrics, req_context)
        at, count = 0, len(keys)
        while at < count:
            key = keys[at]
            start = monotonic()
            chunk = get(key)
            took = monotonic() - start
            if chunk is not None:
                found = HIT if chunk.ref_cnt >= 0 else PENDING
                record(key, label, found, took)
                results.append(found)
                at += 1
                continue
            lookups, holder = _secondaries(key, req_context, tiers)
            if holder is None:
                record(key, label, MISS, took)
                for tier_label, result, duration in lookups:
                    record(key, tier_label, result, duration)
                results.append(RETRY if any(result is RETRY for _, result, _ in lookups) else MISS)
                if results[-1] is MISS:
                    break
                at += 1
                continue
            # The run ends before a chunk the host tier holds: its allocations may evict that one.
            run, members = [(key, took, lookups)], {key}
            for index in range(at + 1, count):
                key = keys[index]
                if key in members:
                    break
                start = monotonic()
                chunk = get(key)
                took = monotonic() - start
                if chunk is not None:
                    break
                lookups, tier = _secondaries(key, req_context, tiers)
                if tier != holder:
                    break
                run.append((key, took, lookups))
                members.add(key)
            slots = primary.promote([key for key, _, _ in run], req_context)
            for key, took, lookups in run[: len(slots) + 1]:
                record(key, label, MISS, took)
                for tier_label, result, duration in lookups:
                    record(key, tier_label, result, duration)
            if slots:
                pending = self._pending_load_submissions.setdefault(holder, {})
                entry = pending.setdefault(req_context.req_id, PendingPromotion(req_context))
                entry.keys.extend(key for key, _, _ in run[: len(slots)])
                entry.chunk_ids.extend(slots)
            results.extend([PENDING] * len(slots))
            if len(slots) < len(run):
                record.flush()
                metrics.on_promotion_allocation_failure()
                results.append(MISS)
                return results
            at += len(run)
        record.flush()
        return results


def _secondaries(
    key: OffloadKey,
    req_context: ReqContext,
    tiers: list[tuple[int, SecondaryTierManager, TierLabel]],
) -> tuple[Lookups, int | None]:
    """The secondary tiers' lookups of `key` that `lookup` makes, in its order, up to the first
    tier holding it, and that tier."""
    lookups: Lookups = []
    for index, tier, label in tiers:
        start = monotonic()
        result = tier.lookup(key, req_context)
        lookups.append((label, result, monotonic() - start))
        if result is HIT:
            return lookups, index
    return lookups, None
