"""The plugin's scheduler: vLLM's, each request on its owner chip (`Owning`), with each chip's
prompt rows a step kept within its share of the launch (`Budget`), and the per-request loops of its
asynchronous one narrowed to the work a served step takes (`NarrowScheduler`).

- A chip's share of a step's rows is --max-num-scheduled-tokens / chips. While decode runs, a chip
  takes prompt rows up to its share less its decode rows, at least `floor` and at most `pieces`.
  With `cap = "always"`, the share bounds every step's rows on a chip, decode rows counted.
- A new request waits for the chip that holds its prefix while that chip has no room, at most
  `holder` steps; then another chip restores the prefix from the host tier.
- With `tails`, a tail (a hand-off, or a prompt with at most `TAIL` rows left) leads its waiting
  queue, and a longer prompt takes only the rows its chip's ready tails leave, at least `CREEP` a
  chip. A longer prompt also stays below the wave the step's decode rows already run, one wave more
  each `PATIENCE` steps it waits, unless a `burst` opens every chip's whole share; between bursts
  every chip leaves its share's last wave.
- vLLM starts the loads of hand-offs ahead of their rows with --max-num-inflight-kv-loads."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final, cast

from typing_extensions import override
from vllm.distributed.kv_events import KVEventBatch
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
from vllm.v1.core.sched.async_scheduler import AsyncScheduler as VllmAsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import (
    CachedRequestData,
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.scheduler import Scheduler as VllmScheduler
from vllm.v1.core.sched.utils import check_sequence_repetition, remove_all
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.metrics.stats import KV_FETCH_IN_PROGRESS, KV_FETCH_WAITING_TO_START
from vllm.v1.request import RequestStatus

from furiosa_opt_vllm.config import Section
from furiosa_opt_vllm.decoder.cache.manager import (
    DECODER,
    TILE,
    Launch,
    Manager,
    handed,
    local_prefill,
    published,
)
from furiosa_opt_vllm.decoder.config.offloading import Preset, preset

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.metrics import ECConnectorStats
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import IterationDetails
    from vllm.v1.core.sched.request_queue import RequestQueue
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request


class Owning:
    """A vLLM scheduler over a cache that keeps each block on one chip, when the worker published
    one: it installs `Manager`, and admits a request only where its chip holds it. vLLM's own
    otherwise."""

    # The manager this scheduler installed, `None` where vLLM's own allocates.
    manager: Manager | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        *args: object,
        **kwargs: object,
    ) -> None:
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)  # pyright: ignore[reportCallIssue]
        section = Section.parse(vllm_config)
        self.replace: int | None = section.replace
        # The steps in a row its chip has refused each placed hand-off.
        self.refusals: dict[str, int] = {}
        self.split: tuple[tuple[int, int], list[int]] | None = None
        launch = published(vllm_config)
        if launch is None:
            return
        chips = launch.chips
        run = (
            launch.classes.places[0][1] - launch.classes.places[0][0]
            if launch.classes is not None
            else kv_cache_config.num_blocks // chips - 1
        )
        length = vllm_config.model_config.max_model_len
        if (
            get_max_concurrency_for_kv_cache_config(
                vllm_config, replace(kv_cache_config, num_blocks=run)
            )
            < 1
        ):
            raise ValueError(
                f"a request of the model's {length} tokens takes all its blocks from one chip, "
                + f"which has {run}; raise the cache's blocks or lower max_model_len"
            )
        step = section.owner_rows
        if step is None and preset(vllm_config) is Preset.DECODE:
            # A decode server's prompt loads its chip by the rows it runs a step, not all it has.
            step = section.pieces or max(1, scheduled(vllm_config, launch) // chips)
        self.manager = Manager.install(
            self.vllm.kv_cache_manager,
            chips,
            step=step,
            eviction=section.eviction,
            margin=self.margin,
            reserved=self.reserved,
            whole=self.vllm.scheduler_reserve_full_isl,
            classes=launch.classes,
        )
        self.cap_windows(vllm_config, section, chips)

    @property
    def vllm(self) -> VllmScheduler:
        return cast("Scheduler", cast("object", self))

    def cap_windows(self, config: VllmConfig, section: Section, chips: int) -> None:
        """Bounds the blocks a windowed group admits a request with by the request's own tokens in
        flight, not the whole batch's."""
        settings = config.scheduler_config
        chunk = settings.max_num_batched_tokens
        if (cap := settings.max_num_scheduled_tokens) is not None:
            chunk = min(chunk, max(1, cap // chips) if section.cap == "always" else cap)
        if settings.long_prefill_token_threshold > 0:
            chunk = min(chunk, settings.long_prefill_token_threshold)
        for single in self.vllm.kv_cache_manager.coordinator.single_type_managers:
            if isinstance(single, SlidingWindowManager):
                single.max_admission_blocks_per_request = type(single).max_admission_blocks(
                    single.manager_config,
                    single.block_size,
                    chunk * config.max_concurrent_batches,
                    config.model_config.max_model_len,
                )

    def reserved(self) -> list[int]:
        """vLLM's reservation of the prefills in flight, by owner, then those no chip owns."""
        vllm, manager = self.vllm, self.manager
        assert manager is not None
        parked, running = vllm._parked_reservations, vllm._inflight_prefills  # pyright: ignore[reportPrivateUsage]
        shape = (vllm.current_step, len(parked) + len(running))
        if self.split is None or self.split[0] != shape:
            held = [0] * (len(manager.queue.queues) + 1)
            for request in running:
                owner = manager.owners.get(request.request_id, -1)
                held[owner] += vllm._request_remaining_blocks(request)  # pyright: ignore[reportPrivateUsage]
            for request, blocks in parked.items():
                held[manager.owners.get(request.request_id, -1)] += blocks
            self.split = (shape, held)
        return self.split[1]

    def margin(self, request: Request, chip: int) -> int:
        """The blocks vLLM keeps free on `chip` past those a waiting `request` takes."""
        vllm = self.vllm
        kept = vllm.kv_cache_manager.watermark_blocks if vllm.running else 0
        if handed(request):
            held = self.reserved()
            kept += held[chip] + held[-1] + vllm._spec_decode_step_blocks  # pyright: ignore[reportPrivateUsage]
        return kept

    def schedule(self, *args: object, **kwargs: object) -> SchedulerOutput:
        self.refusals = {
            name: steps for name, steps in self.refusals.items() if name in self.vllm.requests
        }
        return super().schedule(*args, **kwargs)  # pyright: ignore[reportAttributeAccessIssue]

    def asleep(self, request: Request) -> bool:
        """Whether the connector has no tokens of `request` until another server publishes."""
        side = getattr(self.vllm.connector, "connector_scheduler", None)
        return bool(side is not None and side.asleep(request))

    def fits(self, request: Request) -> bool:
        """Whether a chip holds the blocks a waiting `request` takes, placing it there. A hand-off
        its chip refused `replace` steps in a row takes another. vLLM ends its scan of the waiting
        requests at the first refused allocation, so a request that does not fit is skipped here."""
        manager, name = self.manager, request.request_id
        assert manager is not None
        placement = manager.placement

        def held() -> bool:
            owner = placement.place(request)
            found = placement.search(request, owner)
            return name in placement.owners and placement.fits(request, owner, found)

        if request.num_computed_tokens or self.vllm._holds_kv_blocks(request) or held():  # pyright: ignore[reportPrivateUsage]
            _ = self.refusals.pop(name, None)
            return True
        steps = self.refusals[name] = self.refusals.get(name, 0) + 1
        if not handed(request) or self.replace is None or steps <= self.replace:
            return False
        del self.refusals[name]
        placement.barred = placement.owners.get(name)
        manager.unplace(name)
        try:
            return held()
        finally:
            placement.barred = None

    def update_from_output(
        self, scheduler_output: SchedulerOutput, *args: object, **kwargs: object
    ) -> object:
        manager, requests = self.manager, self.vllm.requests
        if manager is not None:
            # The step wrote its rows' blocks, which join the prefix cache before a finished
            # request frees them.
            for name, count in scheduler_output.num_scheduled_tokens.items():
                request = requests.get(name)
                if request is not None and not request.num_stale_output_tokens:
                    pending = request.num_in_flight_tokens - count
                    ended = request.num_computed_tokens - pending
                    manager.cache_blocks(request, min(ended, request.num_tokens))
        return super().update_from_output(scheduler_output, *args, **kwargs)  # pyright: ignore[reportAttributeAccessIssue]


def scheduled(config: VllmConfig, launch: Launch) -> int:
    """The most rows a step schedules: vLLM's own limit, else the launch's, else a batch's."""
    settings = config.scheduler_config
    return settings.max_num_scheduled_tokens or launch.rows or settings.max_num_batched_tokens


# Prompt rows left of a request that goes ahead of longer prompt work, and the rows a chip a longer
# prompt keeps a step behind tails.
TAIL: Final = 64
CREEP: Final = 8
# Rows a launch of several waves adds a wave; a share of less than two waves goes by tiles.
WAVE: Final = 128
# The requests a chip may own past the least loaded chip and still take a local prefill.
FILL_SLACK: Final = 4
# Steps a prompt waits below the step's wave before it may take the next one.
PATIENCE: Final = 1
# Prefill cohort size and age bound for balancing prompt depths across chips.
DEPTH_COHORT: Final = 64
DEPTH_MAX_AGE: Final = 32


def prompting(request: Request, computed: int) -> bool:
    """Whether `request` still has prompt rows to compute: the tokens it samples from come last."""
    return computed < request.num_prompt_tokens or computed < request.num_tokens - 1


def left(request: Request, computed: int) -> int:
    """The request's prompt rows not yet computed."""
    return max(request.num_prompt_tokens, request.num_tokens - 1) - computed


def tail(request: Request) -> bool:
    """Whether the request's prompt work is a tail: a hand-off, which resumes at its prompt's last
    block-hash boundary, or at most `TAIL` rows left of a prompt it already started."""
    computed = request.num_computed_tokens
    return handed(request) or 0 < computed and left(request, computed) <= TAIL


class Budget(Owning):
    """A step's prompt rows on each chip, as the module says."""

    section: Section
    rows: int
    chunks: int
    wave: int
    always: bool
    steps: int
    decode: list[int]
    left: list[int]
    chips: list[int]
    spare: list[int]
    ceiling: int
    full: set[int]
    demand: list[int]
    crept: list[int]
    long: list[int]
    bursting: bool

    def __init__(self, vllm_config: VllmConfig, *args: object, **kwargs: object) -> None:
        super().__init__(vllm_config, *args, **kwargs)  # pyright: ignore[reportArgumentType]
        self.section = section = Section.parse(vllm_config)
        launch = published(vllm_config)
        # A chip's rows of a step, and the prompt chunks its part of a launch holds.
        self.rows = 1 if launch is None else max(1, scheduled(vllm_config, launch) // launch.chips)
        self.chunks = (launch.pieces if launch else None) or max(1, self.rows // 2)
        self.wave = WAVE if self.rows >= 2 * WAVE and self.rows % WAVE == 0 else TILE
        self.always = section.cap == "always"
        # The steps each prompting request has waited for its chip, once a step (`counted`).
        self.deferred: dict[str, int] = {}
        self.counted: set[str] = set()
        # Each unplaced request's chip of its longest device prefix, `None` for a hitless one.
        self.holders: dict[str, int | None] = {}
        # Requests whose tiers hold nothing to load: they wait for rows, not for a load.
        self.cold: set[str] = set()
        # The new requests the last step let through to vLLM.
        self.admitted: list[Request] = []
        self.steps = 0
        self._cohort_ids: set[str] = set()
        self._cohort_asc: bool = True
        self._cohort_last: int = 0
        self._kv_ready_since: dict[str, int] = {}
        self.begin([], [])

    def begin(self, decode: list[int], budgets: list[int]) -> None:
        """Starts a step of `decode` rows a chip and at most `budgets` prompt rows, none while no
        chip decodes."""
        chips, borrow = len(decode), self.section.borrow
        self.decode, self.left = decode, budgets
        # Every row each chip runs so far.
        self.chips = list(decode)
        self.spare = [0] * chips
        if borrow is not None and budgets and max(decode) <= borrow.decode:
            self.spare = [
                max(0, min(borrow.rows, self.rows - width) - budget)
                for width, budget in zip(decode, budgets, strict=True)
            ]
        self.borrowers: dict[int, str] = {}
        busiest = max(decode, default=0)
        # The end of the busiest chip's wave, past a remainder too small to fill.
        self.ceiling = min(self.rows, max(self.ceil(busiest), busiest + TILE // 2))
        self.full = {
            chip for chip, rows in enumerate(budgets) if rows <= 0 and self.spare[chip] <= 0
        }
        # The rows each chip's ready tails take, and those its longer prompts took.
        self.demand, self.crept = [0] * chips, [0] * chips
        self.long = [0] * chips
        # Once a step: the prompts it admits leave the queue the burst counts.
        self.bursting = bool(budgets) and self.bursts()
        self.counted.clear()

    def ceil(self, rows: int) -> int:
        return -(-rows // self.wave) * self.wave

    def budgets(self, decode: list[int]) -> list[int]:
        """Each chip's prompt rows this step beside its `decode` rows, none while no chip
        decodes."""
        if not any(decode):
            return []
        most = self.section.pieces or self.rows
        return [min(most, max(self.section.floor, self.rows - rows)) for rows in decode]

    @override
    def schedule(self, *args: object, **kwargs: object) -> SchedulerOutput:
        manager, vllm = self.manager, self.vllm
        if manager is None:
            return super().schedule(*args, **kwargs)
        self.steps += 1
        requests, owners = vllm.requests, manager.owners
        self.deferred = {name: held for name, held in self.deferred.items() if name in requests}
        self.holders = {
            name: chip
            for name, chip in self.holders.items()
            if name in requests and name not in owners
        }
        self.cold &= requests.keys()
        for request in self.admitted:
            if request.status is RequestStatus.WAITING and not vllm._holds_kv_blocks(request):  # pyright: ignore[reportPrivateUsage]
                # vLLM left it waiting, so its chip is chosen anew.
                manager.unplace(request.request_id)
        self.admitted.clear()
        decode, prompts = [0] * len(manager.queue.queues), []
        for request in vllm.running:
            if prompting(request, request.num_computed_tokens):
                prompts.append(request)
            elif not finishing(request):
                decode[owners[request.request_id]] += 1
        self.begin(decode, self.budgets(decode))
        for request in prompts:
            self.long[owners[request.request_id]] += not handed(request)
        manager.loads.budgets, manager.placement.closed = list(self.left), self.full
        if self.left and self.section.tails:
            self.lead(prompts)
        elif not self.left and self.always and not self.section.tails and len(self.chips) > 1:
            self._balance_prefill()
        return super().schedule(*args, **kwargs)

    def _seal_cohort(self, queue: RequestQueue) -> None:
        if not isinstance(queue, deque) or not queue:
            return
        items = cast("deque[Request]", queue)
        if self._cohort_ids:
            for req in items:
                if req.request_id in self.cold:
                    continue
                if req.request_id in self._cohort_ids:
                    return
                break
        cold_head: list[Request] = []
        while items and items[0].request_id in self.cold:
            cold_head.append(items.popleft())
        n = min(len(items), DEPTH_COHORT)
        self._cohort_last = n
        if n >= 2:
            batch = [items.popleft() for _ in range(n)]
            batch.sort(key=lambda r: r.num_prompt_tokens, reverse=not self._cohort_asc)
            self._cohort_asc = not self._cohort_asc
            self._cohort_ids = {r.request_id for r in batch}
            items.extendleft(reversed(batch))
        else:
            self._cohort_ids.clear()
        if cold_head:
            items.extendleft(reversed(cold_head))

    def _balance_prefill(self) -> None:
        vllm = self.vllm
        async_q = vllm.async_kv_waiting
        self._seal_cohort(async_q if async_q else vllm.waiting)
        kv_q = vllm.kv_holding_waiting
        if self._cohort_last >= DEPTH_COHORT // 2 or not isinstance(kv_q, deque) or len(kv_q) < 2:
            if self._kv_ready_since:
                self._kv_ready_since.clear()
            return
        holding = cast("deque[Request]", kv_q)
        ready = [r for r in holding if r.status is RequestStatus.WAITING]
        if len(ready) < 2:
            return
        loading = [r for r in holding if r.status is not RequestStatus.WAITING]
        step = self.steps
        since = self._kv_ready_since
        ready_ids = {r.request_id for r in ready}
        for rid in list(since):
            if rid not in ready_ids:
                del since[rid]
        for rid in ready_ids:
            _ = since.setdefault(rid, step)
        anchor = max(
            (min(r.num_prompt_tokens, r.num_computed_tokens + self.rows) for r in vllm.running),
            default=ready[0].num_prompt_tokens,
        )

        def order_key(req: Request) -> tuple[int, int, int]:
            depth = req.num_prompt_tokens
            aged = 0 if step - since[req.request_id] >= DEPTH_MAX_AGE else 1
            return (aged, 0, -depth) if depth <= anchor else (aged, 1, depth)

        ready.sort(key=order_key)
        holding.clear()
        holding.extend(ready)
        holding.extend(loading)

    def lead(self, prompts: list[Request]) -> None:
        """Puts the tails first in each waiting queue, and counts the rows of the ready ones that
        each chip's launch still has a chunk for beside its running longer prompts."""
        vllm, manager = self.vllm, self.manager
        assert manager is not None
        owners, granule = manager.owners, vllm.hash_block_size
        chunks = [self.chunks] * len(self.chips)
        for request in prompts:
            chunks[owners[request.request_id]] -= not tail(request)
        holding, waiting = vllm.kv_holding_waiting, vllm.waiting

        def loading(request: Request) -> bool:
            return (
                request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
                and request.request_id not in vllm.finished_recving_kv_req_ids
            )

        def start(request: Request) -> tuple[int, int]:
            """The decode rows beside which a loaded request starts, tails first, loading last."""
            owner = owners.get(request.request_id)
            if owner is None or loading(request):
                return (2, self.rows + 1)
            return (0 if self.leads(request) else 1, self.decode[owner])

        front(holding, sorted(holding, key=start))
        front(waiting, list(filter(self.leads, waiting)))
        async_q = vllm.async_kv_waiting
        if async_q:
            front(async_q, list(filter(self.leads, async_q)))
        # A connector loads a new hand-off first, so its rows run in a later step.
        ready = [*prompts, *holding, *(waiting if vllm.connector is None else ())]
        for request in ready:
            computed = request.num_computed_tokens
            if (
                loading(request)
                or (not computed and vllm.connector is not None)
                or not prompting(request, computed)
                or not self.leads(request)
                or self.asleep(request)
            ):
                continue
            owner = owners.get(request.request_id)
            chip = chunks.index(max(chunks)) if owner is None else owner
            if chunks[chip] > 0:
                chunks[chip] -= 1
                last = (request.num_prompt_tokens - 1) // granule * granule
                self.demand[chip] += left(request, computed or last)

    def leads(self, request: Request) -> bool:
        return tail(request) and not self.borrows(request)

    def borrows(self, request: Request) -> bool:
        """Whether `request` takes the rows a narrow decode step leaves (`Section.borrow`)."""
        return any(self.spare) and (
            DECODER in (request.kv_transfer_params or {}) or local_prefill(request)
        )

    def allowed(self, chip: int, request: Request) -> int:
        """The prompt rows `request` may take on `chip` this step."""
        budget, name = self.left[chip], request.request_id
        if self.borrows(request):
            if self.borrowers.get(chip, name) != name:
                return 0
            return max(0, budget + self.spare[chip] - self.demand[chip])
        if not self.section.tails:
            return budget
        waited = self.deferred.get(name, 0)
        if self.wave == TILE:
            free = handed(request) or waited >= PATIENCE
            return budget if free else min(budget, max(0, self.ceiling - self.chips[chip]))
        # Once any chip enters a higher wave, every chip may fill it.
        ceiling = self.rows if self.bursting else max(self.ceiling, self.ceil(max(self.chips)))
        if handed(request):
            # A small tail starts no wave of its own unless decode nearly fills the current one.
            if self.ceiling - self.decode[chip] < TILE:
                return budget
        else:
            ceiling = max(ceiling, self.ceiling + waited // PATIENCE * self.wave)
        # The steps between bursts run a wave less, and leave the last one to a burst.
        whole = self.bursting or self.section.burst is None
        limit = self.rows if whole else max(self.ceiling, self.rows - self.wave)
        return min(budget, max(0, min(limit, ceiling) - self.chips[chip]))

    def bursts(self) -> bool:
        burst = self.section.burst
        return (
            burst is not None
            and self.steps % burst.period < burst.active
            and len(self.vllm.waiting) + len(self.vllm.kv_holding_waiting) >= burst.waiting
        )

    def defer(self, request: Request) -> None:
        """Counts a step `request` waits for its chip, once a step."""
        if request.request_id not in self.counted:
            self.counted.add(request.request_id)
            self.deferred[request.request_id] = self.deferred.get(request.request_id, 0) + 1

    def loads(self, request: Request) -> bool:
        """Whether a new `request` may only start a load this step, which takes no rows."""
        return (
            not request.num_computed_tokens
            and self.vllm.connector is not None
            and request.request_id not in self.cold
        )

    def closed(self, request: Request) -> tuple[set[int], bool]:
        """The chips that take no new `request` this step, and whether some only lack rows."""
        manager, chips = self.manager, range(len(self.chips))
        assert manager is not None
        owned, long = manager.loads.requests, self.section.tails and not handed(request)
        if not self.left:
            blocked = self.full | self.capped()
            if self.loads(request) and len(blocked) == len(self.chips):
                return set(), False
            return blocked, False
        closed = set() if self.loads(request) else self.full | self.capped()
        if self.loads(request) and handed(request):
            manager.loads.tally()
            most = self.rows + max(8, self.rows // 32)
            return {chip for chip in chips if manager.loads.rows[chip] >= most}, False
        if long:
            closed |= {chip for chip in chips if self.long[chip] >= self.chunks - 2}
        if handed(request) or long and len(closed) < len(chips):
            # Loads and prefills follow the requests a chip owns, not a dip in its decode rows.
            least = min(owned[chip] for chip in chips if handed(request) or chip not in closed)
            slack = 1 if handed(request) else FILL_SLACK
            closed |= {chip for chip in chips if owned[chip] > least + slack}
        if self.borrows(request) or self.loads(request):
            return closed, False
        short = {chip for chip in set(chips) - closed if self.allowed(chip, request) <= 0}
        return closed | short, bool(short)

    def capped(self) -> set[int]:
        """The chips whose share binds every row and is taken."""
        return {chip for chip, rows in enumerate(self.chips) if self.always and rows >= self.rows}

    def holder(self, request: Request) -> int | None:
        """The chip of `request`'s longest device prefix, `None` where no chip holds one."""
        name = request.request_id
        if name not in self.holders:
            assert self.manager is not None
            hits = self.manager.hits(request)
            self.holders[name] = hits.index(max(hits)) if any(hits) else None
        return self.holders[name]

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        """vLLM's check, then whether the request's chip has room for it this step: vLLM skips a
        refused request and scans on."""
        manager, name = self.manager, request.request_id
        ready = super()._handle_blocked_waiting_request  # pyright: ignore[reportAttributeAccessIssue]
        if manager is None or not prompting(request, request.num_computed_tokens):
            return ready(request)
        placement = manager.placement
        new = name not in manager.owners and not request.num_computed_tokens
        closed, barred = self.full, None
        if new:
            if request.status is RequestStatus.WAITING and self.asleep(request):
                return False
            closed, short = self.closed(request)
            if len(closed) == len(self.chips):
                if short and self.section.burst is None:
                    self.defer(request)
                return False
            if placement.refused(request, closed):
                return False
            holder = None if handed(request) else self.holder(request)
            if holder is not None and holder in closed:
                patience = self.section.holder
                if patience is None or self.deferred.get(name, 0) < patience:
                    self.defer(request)
                    return False
                barred = holder
        placement.closed, placement.barred = closed, barred
        try:
            admitted = ready(request) and self.fits(request) and not self.asleep(request)
        finally:
            placement.closed, placement.barred = self.full, None
        if admitted:
            owner = manager.owners[name]
            admitted = not (new and owner in closed) and self.room(owner, request)
        if new and admitted:
            self.long[manager.owners[name]] += self.section.tails and not handed(request)
            self.admitted.append(request)
        elif new:
            manager.unplace(name)
        return admitted

    def room(self, chip: int, request: Request) -> bool:
        """Whether `chip` takes rows of `request` this step, or it needs none yet."""
        if self.loads(request):
            return True
        if chip in self.full or chip in self.capped():
            return False
        if self.left and self.allowed(chip, request) <= 0:
            self.defer(request)
            return False
        return True

    def _reserve_prefill_lookahead(self, request: Request, computed: int, tokens: int) -> int:
        """vLLM's rows of `request` this step past its `computed` tokens, at most its chip's."""
        manager, name = self.manager, request.request_id
        reserve = super()._reserve_prefill_lookahead  # pyright: ignore[reportAttributeAccessIssue]
        if manager is None or not prompting(request, computed):
            return reserve(request, computed, tokens)
        chip = manager.owners.get(name)
        if chip is None:
            return reserve(request, computed, min(tokens, self.rows))
        if not request.num_computed_tokens:
            self.cold.add(name)
        borrows = self.borrows(request)
        short = self.section.tails and (tail(request) or left(request, computed) <= TAIL)
        crowds = bool(self.left) and self.section.tails and not short and not borrows
        if not borrows:
            tokens = min(tokens, self.rows)
            if self.section.borrow is not None and self.section.pieces is not None:
                tokens = min(tokens, self.section.pieces)
        wanted, throttled = tokens, False
        if self.left:
            most = self.allowed(chip, request)
            tokens, throttled = min(tokens, most), crowds and most < self.left[chip]
            if crowds:
                # A longer prompt leaves its chip's ready tails their rows.
                most = self.left[chip] if self.wave == TILE else most
                tokens = min(tokens, max(0, CREEP - self.crept[chip], most - self.demand[chip]))
        if self.always:
            tokens = min(tokens, max(0, self.rows - self.chips[chip]))
        tokens = 0 if chip in self.full else reserve(request, computed, tokens)
        self.chips[chip] += tokens
        if self.left and (not tokens or throttled and (self.wave == TILE or tokens < wanted)):
            self.defer(request)
        elif tokens and (not crowds or self.wave > TILE and tokens == wanted):
            _ = self.deferred.pop(name, None)
        if not self.left:
            return tokens
        extra = min(tokens, self.spare[chip]) if borrows else 0
        if borrows and tokens:
            self.borrowers[chip] = name
        self.spare[chip] -= extra
        self.left[chip] -= tokens - extra
        if self.left[chip] <= 0 and self.spare[chip] <= 0:
            self.full.add(chip)
        if crowds:
            self.crept[chip] += tokens
        elif short and not borrows:
            self.demand[chip] = max(0, self.demand[chip] - tokens)
        return tokens


def finishing(request: Request) -> bool:
    """Whether the steps in flight already sample `request`'s last token."""
    placeholders = request.num_output_placeholders
    return (
        placeholders > 0
        and request.num_computed_tokens + 2 - placeholders
        >= request.num_prompt_tokens + request.max_tokens
    )


def front(queue: RequestQueue, requests: list[Request]) -> None:
    """Moves `requests` of `queue` to its front, in their order."""
    if any(held is not first for held, first in zip(queue, requests, strict=False)):
        queue.remove_requests(requests)
        queue.prepend_requests(reversed(requests))


def stop(request: Request, limit: int) -> bool:
    """vLLM's `check_stop` of `request`'s last output token, `limit` its model's length."""
    assert not request.pooling_params
    params = request.sampling_params
    assert params is not None
    tokens = request._output_token_ids  # pyright: ignore[reportPrivateUsage]
    last = tokens[-1]
    if last == params.eos_token_id:
        request.status = RequestStatus.FINISHED_STOPPED
        return True
    if last in (params.stop_token_ids or ()):
        request.status = RequestStatus.FINISHED_STOPPED
        request.stop_reason = last
        return True
    if len(request._all_token_ids) >= limit or len(tokens) >= request.max_tokens:  # pyright: ignore[reportPrivateUsage]
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        return True
    if len(tokens) < params.min_tokens:
        return False
    detection = params.repetition_detection
    if detection is not None and check_sequence_repetition(request.output_token_ids, detection):
        request.status = RequestStatus.FINISHED_REPETITION
        request.stop_reason = "repetition_detected"
        return True
    return False


class NarrowScheduler(VllmAsyncScheduler):
    """vLLM's asynchronous scheduler, its per-request loops narrowed to the work a served step
    takes.

    - A step whose output carries only sampled tokens and the KV connector's (`plain`) runs
      `update_from_output` without vLLM's branches for drafts, logprobs, pooling, sampling masks, an
      encoder-only model, aux output, performance metrics and failed loads; any other step runs
      vLLM's own body. A request's output token updates its state through one method
      (`_update_request_with_output`) and one stop check (`stop`).
    - A scheduled step advances its requests in one pass (`_update_after_schedule`), and its running
      requests' cached data take one pass without the pipeline-parallel branch.
    - Debt: the bodies follow vLLM 0.35.0's `Scheduler.update_from_output`,
      `AsyncScheduler._update_request_with_output`, `Scheduler._update_request_with_output`,
      `check_stop`, `AsyncScheduler._update_after_schedule`, `Scheduler._update_after_schedule` and
      `Scheduler._make_cached_request_data` (vllm/v1/core/sched/scheduler.py, async_scheduler.py and
      utils.py), and `StructuredOutputManager.accept_tokens` accepting every token of a request
      without a grammar. Upstream, vLLM would split the per-request part of `update_from_output`
      into a method a scheduler overrides, check a step's features once instead of once a request,
      and advance a step's requests in the asynchronous scheduler's one loop."""

    current_step: int
    prefill_capacity_bound: bool
    sched_step_seq: int
    processed_step_seq: int
    running: list[Request]
    finished_req_ids: set[str]
    reset_preempted_req_ids: set[str]
    _spec_token_placeholders: list[int]
    _step_fast_cache: dict[
        int,
        tuple[list[str], list[Request], list[Any], list[int] | None],  # pyright: ignore[reportExplicitAny]
    ]

    @override
    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        running = self.running
        n_run = len(running)
        token_budget = self.max_num_scheduled_tokens
        input_budget = self.scheduler_config.max_num_batched_tokens
        if (
            n_run == 0
            or throttle_prefills
            or self._pause_state != PauseState.UNPAUSED
            or n_run > token_budget
            or n_run > input_budget
            or self.lora_config is not None
            or self.vllm_config.speculative_config is not None
            or self.need_mamba_block_aligned_split
            or self.num_prefill_lookahead
            or self.num_lookahead_tokens != 0
            or self.is_encoder_decoder
            or self.ec_connector is not None
            or self.aux_output_connector is not None
            or (self.collect_stats and self.observability_config.enable_logging_iteration_details)
            or self.vllm_config.profiler_config.profiler is not None
            or self.use_pp
            or self.pp_microbatch_cap is not None
            or self.num_sampled_tokens_per_step != 1
            or self.num_spec_tokens != 0
            or self.dynamic_sd_lookup is not None
        ):
            return super().schedule(throttle_prefills=throttle_prefills)

        kv_mgr: Any = self.kv_cache_manager  # pyright: ignore[reportExplicitAny]
        quiet_map = getattr(kv_mgr, "quiet", None)
        if quiet_map is None or getattr(kv_mgr, "shared", 0) < 1 or getattr(kv_mgr, "leases", None):
            return super().schedule(throttle_prefills=throttle_prefills)

        next_cur_step = self.current_step + 1
        max_model_len = self.max_model_len
        running_st = RequestStatus.RUNNING
        quiet_get = quiet_map.get
        len_fn = len
        needs_no_more = self._needs_no_more_steps

        has_waiting_work = bool(
            self.kv_holding_waiting
            or self.async_kv_waiting
            or (
                self.waiting
                and n_run + self.num_waiting_for_streaming_input < self.max_num_active_reqs
            )
        )

        req_ids: list[str] = []
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        plain_reqs: list[Request] = []
        plain_quiets: list[Any] = []  # pyright: ignore[reportExplicitAny]
        need_alloc: list[tuple[int, Request, Any, int, int, int]] = []  # pyright: ignore[reportExplicitAny]
        other_running: list[tuple[int, Request]] = []
        req_ids_add = req_ids.append
        comp_add = num_computed_tokens.append
        out_add = num_output_tokens.append
        plain_add = plain_reqs.append
        pquiet_add = plain_quiets.append
        need_alloc_add = need_alloc.append
        other_add = other_running.append
        other_interleaved = False
        slot = 0

        for req in running:
            if req.mm_features or req.spec_token_ids or req.status is not running_st:
                return super().schedule(throttle_prefills=throttle_prefills)
            ph = req.num_output_placeholders
            comp = req.num_computed_tokens
            prompt_len = req.num_prompt_tokens
            if ph > 0 and comp + 1 >= prompt_len + req.max_tokens and needs_no_more(req):
                continue
            if next_cur_step < req.next_decode_eligible_step:
                continue
            n_all = len_fn(req._all_token_ids)  # pyright: ignore[reportPrivateUsage]
            rid = req.request_id
            if (
                comp >= prompt_len
                and comp + 1 == n_all + ph
                and comp + 1 < max_model_len
                and req.structured_output_request is None
                and (quiet := quiet_get(rid)) is not None
            ):
                if other_running:
                    other_interleaved = True
                req_ids_add(rid)
                comp_add(comp)
                out_add(len_fn(req._output_token_ids) + ph)  # pyright: ignore[reportPrivateUsage]
                plain_add(req)
                pquiet_add(quiet)
                need = comp + 1
                processed = comp - req.num_in_flight_tokens
                if processed < 0:
                    processed = 0
                if need > quiet.least or processed >= quiet.first:
                    need_alloc_add((slot, req, quiet, comp, need, processed))
            else:
                req_ids_add(rid)
                comp_add(comp)
                out_add(len_fn(req._output_token_ids) + ph)  # pyright: ignore[reportPrivateUsage]
                other_add((slot, req))
            slot += 1

        n_plain = len_fn(plain_reqs)
        n_other = len_fn(other_running)
        n_sched_run = slot

        num_running_c, num_waiting_c = self.get_request_counts()
        num_eligible_reqs = num_running_c + num_waiting_c
        long_prefill_token_threshold = (
            self.scheduler_config.long_prefill_token_threshold
            if self.scheduler_config.enable_chunked_prefill and num_eligible_reqs > 1
            else 0
        )
        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
            long_prefill_token_threshold = max(
                long_prefill_token_threshold, input_budget // num_eligible_reqs
            )

        other_toks = 0
        if n_other:
            cap_other = (
                long_prefill_token_threshold if long_prefill_token_threshold > 0 else max_model_len
            )
            for _, other_req in other_running:
                rem = other_req.num_tokens - other_req.num_computed_tokens
                if rem < 1:
                    rem = 1
                elif rem > cap_other:
                    rem = cap_other
                other_toks += rem
            eff_budget = min(token_budget, input_budget)
            if n_plain > eff_budget or (other_interleaved and n_plain + other_toks > eff_budget):
                return super().schedule(throttle_prefills=throttle_prefills)
            other_toks = min(other_toks, eff_budget - n_plain)

        # Verify exact per-chip free-block headroom before mutating KV manager state.
        if need_alloc or n_other:
            free_q = kv_mgr.block_pool.free_block_queue
            st_mgrs = kv_mgr.coordinator.single_type_managers
            cls_groups = free_q.classes.groups
            n_places = len_fn(free_q.classes.places)
            n_chips = len_fn(free_q.queues)
            owners = kv_mgr.owners
            per_chip = [[0] * n_places for _ in range(n_chips)]
            if need_alloc:
                n_g = len_fn(st_mgrs)
                for item in need_alloc:
                    req = item[1]
                    quiet = item[2]
                    need = item[4]
                    chip = owners.get(req.request_id, 0)
                    vec = per_chip[chip]
                    slots = quiet.slots
                    for g in range(n_g):
                        if need > slots[g]:
                            vec[cls_groups[g]] += 1
            if n_other:
                for _, other_req in other_running:
                    chip = owners.get(other_req.request_id, 0)
                    vec = per_chip[chip]
                    rem = other_req.num_tokens - other_req.num_computed_tokens
                    if rem < 1:
                        rem = 1
                    if rem > other_toks:
                        rem = other_toks
                    for g, mgr in enumerate(st_mgrs):
                        vec[cls_groups[g]] += (rem // mgr.block_size) + 2
            for chip in range(n_chips):
                if not free_q.fits_needs(chip, per_chip[chip]):
                    return super().schedule(throttle_prefills=throttle_prefills)

        self.current_step = next_cur_step
        kv_mgr.new_step_starts()
        kv_mgr.searched = None
        kv_rows = kv_mgr.rows
        if kv_rows is not None:
            kv_non_unit = kv_mgr.non_unit
            kv_taken = kv_mgr.taken
            kv_stale = kv_mgr.stale
            if kv_non_unit or len_fn(kv_taken) != n_run:
                for rid in req_ids:
                    if rid in kv_non_unit or rid not in kv_taken:
                        kv_stale.add(rid)

        new_block_ids: list[tuple[list[int], ...] | None] = [None] * n_sched_run
        num_scheduled_tokens: dict[str, int] = dict.fromkeys(req_ids, 1)
        token_budget -= n_plain
        input_budget -= n_plain
        other_scheduled: list[tuple[Request, int]] = []
        if not other_interleaved:
            if need_alloc and not kv_mgr.decode_batch(
                need_alloc, new_block_ids, push_frontiers=False
            ):
                raise RuntimeError("unexpected decode allocation failure in fast path")
            if n_other:
                has_custom_prefill_lookahead = (
                    type(self)._reserve_prefill_lookahead
                    is not VllmScheduler._reserve_prefill_lookahead
                )
                alloc_slots = kv_mgr.allocate_slots
                empty_blocks = kv_mgr.empty_kv_cache_blocks
                skipped_slots: list[int] = []
                for o_slot, req in other_running:
                    comp = req.num_computed_tokens
                    ph = req.num_output_placeholders
                    n_all = len_fn(req._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                    num_new_tokens = n_all + ph - comp
                    if 0 < long_prefill_token_threshold < num_new_tokens:
                        num_new_tokens = long_prefill_token_threshold
                    if token_budget < num_new_tokens:
                        num_new_tokens = token_budget
                    if input_budget < num_new_tokens:
                        num_new_tokens = input_budget
                    max_pos_tokens = max_model_len - comp - 1
                    if max_pos_tokens < num_new_tokens:
                        num_new_tokens = max_pos_tokens
                    if has_custom_prefill_lookahead:
                        num_new_tokens = self._reserve_prefill_lookahead(req, comp, num_new_tokens)
                    if num_new_tokens <= 0:
                        skipped_slots.append(o_slot)
                        del num_scheduled_tokens[req.request_id]
                        continue
                    blks = alloc_slots(req, num_new_tokens, num_lookahead_tokens=0)
                    if blks is None:
                        raise RuntimeError("unexpected prefill allocation failure in fast path")
                    num_scheduled_tokens[req.request_id] = num_new_tokens
                    if blks is not empty_blocks:
                        groups = blks.blocks
                        for g in groups:
                            if g:
                                new_block_ids[o_slot] = tuple(
                                    [[b.block_id for b in grp] if grp else [] for grp in groups]
                                )
                                break
                    token_budget -= num_new_tokens
                    input_budget -= num_new_tokens
                    other_scheduled.append((req, num_new_tokens))
                if skipped_slots:
                    for o_slot in reversed(skipped_slots):
                        del req_ids[o_slot]
                        del new_block_ids[o_slot]
                        del num_computed_tokens[o_slot]
                        del num_output_tokens[o_slot]
        else:
            has_custom_prefill_lookahead = (
                type(self)._reserve_prefill_lookahead
                is not VllmScheduler._reserve_prefill_lookahead
            )
            alloc_slots = kv_mgr.allocate_slots
            empty_blocks = kv_mgr.empty_kv_cache_blocks
            skipped_slots = []
            na_i = 0
            n_na = len_fn(need_alloc)
            for o_slot, req in other_running:
                if na_i < n_na and need_alloc[na_i][0] < o_slot:
                    na_end = na_i
                    while na_end < n_na and need_alloc[na_end][0] < o_slot:
                        na_end += 1
                    if not kv_mgr.decode_batch(
                        need_alloc[na_i:na_end], new_block_ids, push_frontiers=False
                    ):
                        raise RuntimeError("unexpected decode allocation failure in fast path")
                    na_i = na_end
                comp = req.num_computed_tokens
                ph = req.num_output_placeholders
                n_all = len_fn(req._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                num_new_tokens = n_all + ph - comp
                if 0 < long_prefill_token_threshold < num_new_tokens:
                    num_new_tokens = long_prefill_token_threshold
                if token_budget < num_new_tokens:
                    num_new_tokens = token_budget
                if input_budget < num_new_tokens:
                    num_new_tokens = input_budget
                max_pos_tokens = max_model_len - comp - 1
                if max_pos_tokens < num_new_tokens:
                    num_new_tokens = max_pos_tokens
                if has_custom_prefill_lookahead:
                    num_new_tokens = self._reserve_prefill_lookahead(req, comp, num_new_tokens)
                if num_new_tokens <= 0:
                    skipped_slots.append(o_slot)
                    del num_scheduled_tokens[req.request_id]
                    continue
                blks = alloc_slots(req, num_new_tokens, num_lookahead_tokens=0)
                if blks is None:
                    raise RuntimeError("unexpected prefill allocation failure in fast path")
                num_scheduled_tokens[req.request_id] = num_new_tokens
                if blks is not empty_blocks:
                    groups = blks.blocks
                    for g in groups:
                        if g:
                            new_block_ids[o_slot] = tuple(
                                [[b.block_id for b in grp] if grp else [] for grp in groups]
                            )
                            break
                token_budget -= num_new_tokens
                input_budget -= num_new_tokens
                other_scheduled.append((req, num_new_tokens))
            if na_i < n_na and not kv_mgr.decode_batch(
                need_alloc[na_i:], new_block_ids, push_frontiers=False
            ):
                raise RuntimeError("unexpected decode allocation failure in fast path")
            if skipped_slots:
                for o_slot in reversed(skipped_slots):
                    del req_ids[o_slot]
                    del new_block_ids[o_slot]
                    del num_computed_tokens[o_slot]
                    del num_output_tokens[o_slot]

        scheduled_new_reqs: list[Request] = []
        new_reqs_data: list[NewRequestData] = []
        has_sync_kv_loads = False
        if has_waiting_work:
            scheduled_new_reqs, new_reqs_data, has_sync_kv_loads, token_budget, input_budget = (
                self._schedule_waiting_fast(
                    token_budget,
                    input_budget,
                    long_prefill_token_threshold,
                    num_scheduled_tokens,
                )
            )
        else:
            _, num_waiting_after = self.get_request_counts()
            self.prefill_capacity_bound = num_waiting_after > len_fn(self.deferred_waiting)

        total_num_scheduled_tokens = (
            n_plain
            if not other_scheduled and not scheduled_new_reqs
            else sum(num_scheduled_tokens.values())
        )
        cached_reqs_data = CachedRequestData(
            req_ids=req_ids,
            new_token_ids=[],
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )
        boundary_state_offloads = kv_mgr.take_boundary_state_offloads()
        kv_connector_block_state = None
        if self.connector is not None:
            block_state_req_ids = set(num_scheduled_tokens)
            if boundary_state_offloads:
                block_state_req_ids.update(
                    rid for rid in boundary_state_offloads if rid in self.requests
                )
            kv_connector_block_state = KVConnectorBlockState(
                req_ids=block_state_req_ids,
                resolve_block_ids=kv_mgr.get_block_ids,
                boundary_state_offloads=boundary_state_offloads,
            )
        kv_cache_block_copies, cow_retained_blocks = kv_mgr.take_kv_cache_block_copies()
        if kv_cache_block_copies:
            self._free_cow_retained_blocks(cow_retained_blocks, self.sched_step_seq + 1)
        encoder_input_updates = (
            self._get_encoder_input_updates(num_scheduled_tokens, new_reqs_data, {})
            if new_reqs_data
            else {}
        )
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            iteration_details=None,
            preempted_req_ids=self.reset_preempted_req_ids,
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_cache_events=self.encoder_cache_manager.take_events() or None,
            encoder_cache_epoch=self._encoder_cache_epoch,
            encoder_input_updates=encoder_input_updates,
            new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
            has_sync_kv_loads=has_sync_kv_loads,
            has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
            kv_cache_block_copies=kv_cache_block_copies or None,
            kv_connector_block_state=kv_connector_block_state,
            num_spec_tokens_to_schedule=0,
            skip_drafts=self.can_skip_drafts,
        )
        if self.connector is not None:
            scheduler_output.kv_connector_metadata = self._build_kv_connector_meta(
                self.connector, scheduler_output
            )
            scheduler_output.kv_connector_block_state = None
        fenced = self.defer_block_free
        if fenced and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1
        sched_seq = self.sched_step_seq
        use_v2 = getattr(self, "use_v2_model_runner", True)
        next_step = next_cur_step + self.decode_stagger if use_v2 else 0
        empty_ph: list[int] = []
        self._spec_token_placeholders = empty_ph
        frontiers = kv_mgr.frontiers
        for req, quiet in zip(plain_reqs, plain_quiets, strict=True):
            fq = quiet.frontiers
            if fq is None:
                fq = quiet.frontiers = frontiers[req.request_id]
            comp = req.num_computed_tokens + 1
            ph = req.num_output_placeholders
            fq.append(comp - ph if ph > 0 else comp)
            req.num_computed_tokens = comp
            req.num_in_flight_tokens += 1
            if fenced:
                req.last_sched_seq = sched_seq
            if req.is_prefill_chunk:
                req.is_prefill_chunk = False
            req.num_output_placeholders = ph + 1
            if use_v2:
                req.next_decode_eligible_step = next_step
        if not other_interleaved:
            step_cache: (
                dict[
                    int,
                    tuple[list[str], list[Request], list[Any], list[int] | None],  # pyright: ignore[reportExplicitAny]
                ]
                | None
            ) = getattr(self, "_step_fast_cache", None)
            if step_cache is None:
                step_cache = {}
                self._step_fast_cache = step_cache
            elif len_fn(step_cache) >= 4:
                step_cache.clear()
            if not other_scheduled and not scheduled_new_reqs:
                step_cache[id(scheduler_output)] = (req_ids, plain_reqs, plain_quiets, None)
            else:
                all_rids = (
                    req_ids
                    if not scheduled_new_reqs
                    else [*req_ids, *(r.request_id for r in scheduled_new_reqs)]
                )
                all_reqs = [
                    *plain_reqs,
                    *(r for r, _ in other_scheduled),
                    *scheduled_new_reqs,
                ]
                all_quiets = [
                    *plain_quiets,
                    *(None for _ in other_scheduled),
                    *(None for _ in scheduled_new_reqs),
                ]
                all_sched = [
                    *([1] * n_plain),
                    *(s for _, s in other_scheduled),
                    *(num_scheduled_tokens[r.request_id] for r in scheduled_new_reqs),
                ]
                step_cache[id(scheduler_output)] = (all_rids, all_reqs, all_quiets, all_sched)
        if other_scheduled or scheduled_new_reqs:
            prefills = self._inflight_prefills
            has_prefills = bool(prefills)
            structured = pending = False
            for req, scheduled in (
                *other_scheduled,
                *((r, num_scheduled_tokens[r.request_id]) for r in scheduled_new_reqs),
            ):
                computed = req.num_computed_tokens + scheduled
                req.num_computed_tokens = computed
                req.num_in_flight_tokens += scheduled
                if fenced:
                    req.last_sched_seq = sched_seq
                ph = req.num_output_placeholders
                is_chunk = computed < len_fn(req._all_token_ids) + ph  # pyright: ignore[reportPrivateUsage]
                req.is_prefill_chunk = is_chunk
                if is_chunk:
                    continue
                if req.structured_output_request is not None:
                    structured = True
                    if ph > 0:
                        pending = True
                if has_prefills:
                    prefills.discard(req)
                req.num_output_placeholders = ph + 1
                req.spec_token_ids = empty_ph
                if use_v2:
                    req.next_decode_eligible_step = next_step
            scheduler_output.has_structured_output_requests |= structured
            scheduler_output.pending_structured_output_tokens |= pending
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()
        return scheduler_output

    def _schedule_waiting_fast(
        self,
        token_budget: int,
        input_budget: int,
        long_prefill_token_threshold: int,
        num_scheduled_tokens: dict[str, int],
    ) -> tuple[list[Request], list[NewRequestData], bool, int, int]:
        if self.cache_aware_window:
            self._reorder_waiting_by_cached_prefix()
        scheduled_new_reqs: list[Request] = []
        new_reqs_data: list[NewRequestData] = []
        has_sync_kv_loads = False
        step_skipped_waiting: deque[Request] = deque()
        step_skipped_kv_holding: deque[Request] = deque()
        step_skipped_async_kv: deque[Request] = deque()
        step_started_kv_loads: list[Request] = []
        scheduled_timestamp = time.monotonic() if self.collect_stats else 0.0

        def skip_request(from_queue: RequestQueue) -> None:
            request_to_skip = from_queue.pop_request()
            self.deferred_waiting.add(request_to_skip)
            holds_blocks = self._holds_kv_blocks(request_to_skip)
            if holds_blocks and from_queue is not self.kv_holding_waiting:
                step_started_kv_loads.append(request_to_skip)
            elif holds_blocks:
                step_skipped_kv_holding.appendleft(request_to_skip)
            elif from_queue is self.async_kv_waiting:
                step_skipped_async_kv.appendleft(request_to_skip)
            else:
                step_skipped_waiting.appendleft(request_to_skip)

        num_async_kv_loads = 0
        waiting_admitted = 0
        section = cast("Section | None", getattr(self, "section", None))
        decode_paced = section is not None and section.burst is not None
        step_cap = 12 if decode_paced else 0
        chips = cast("list[int] | None", getattr(self, "chips", None))
        holding_cap = (16 * len(chips) if chips else 64) if decode_paced else 0
        cfg_max_loads = self.scheduler_config.max_async_kv_loads_per_step
        if cfg_max_loads:
            max_async_kv_loads = min(cfg_max_loads, step_cap) if step_cap else cfg_max_loads
        else:
            max_async_kv_loads = step_cap if step_cap else float("inf")
        take_async_kv = True
        kv_mgr = self.kv_cache_manager
        connector = self.connector
        block_size = self.block_size
        prefix_replay_tokens = self.prefix_replay_tokens
        enable_chunked = self.scheduler_config.enable_chunked_prefill

        while True:
            num_running = len(self.running) + self.num_waiting_for_streaming_input
            loads_only = num_running >= self.max_num_active_reqs or token_budget <= 0
            if not loads_only:
                request_queue: RequestQueue | None = self.kv_holding_waiting
                if not request_queue:
                    if step_cap and waiting_admitted >= step_cap and num_async_kv_loads >= step_cap:
                        break
                    request_queue = self._next_waiting_queue(take_async_kv)
            elif take_async_kv and self.scheduler_config.max_num_inflight_kv_loads:
                request_queue = self.async_kv_waiting
            else:
                break
            if not request_queue or (not loads_only and input_budget <= 0):
                break
            if (
                step_cap
                and request_queue is not self.kv_holding_waiting
                and waiting_admitted >= step_cap
                and num_async_kv_loads >= max_async_kv_loads
            ):
                break

            request = request_queue.peek_request()
            request_id = request.request_id
            if not self._handle_blocked_waiting_request(request):
                skip_request(request_queue)
                if request_queue is not self.kv_holding_waiting and len(step_skipped_waiting) >= 24:
                    break
                continue
            if request.num_stale_output_tokens and not request.drop_stale_output:
                skip_request(request_queue)
                continue

            num_external_computed_tokens = 0
            load_kv_async = False
            connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0
            did_prefix_cache_lookup = False
            window_loaded = False

            if request.num_computed_tokens == 0:
                if request.resumable and self.num_hash_lookahead_tokens:
                    request.block_hashes.clear()
                    request.update_block_hashes()
                did_prefix_cache_lookup = True
                (
                    new_computed_blocks,
                    num_new_local_computed_tokens,
                    request.shared_prefix_boundary,
                    hit_diverged,
                ) = self._get_local_prefix_cache_hit(request, None)

                if connector is not None:
                    partial_tail = num_new_local_computed_tokens % block_size
                    block_aligned_local = num_new_local_computed_tokens - partial_tail
                    ext_tokens, load_kv_async = connector.get_num_new_matched_tokens(
                        request, block_aligned_local
                    )
                    if request.skip_reading_external_kv:
                        ext_tokens, load_kv_async = 0, False
                    if ext_tokens is None:
                        skip_request(request_queue)
                        continue
                    if prefix_replay_tokens and not (
                        ext_tokens and self._load_restores_replay_window(request)
                    ):
                        ext_tokens -= ext_tokens % block_size
                        load_kv_async = load_kv_async and ext_tokens > 0
                    if partial_tail and ext_tokens > partial_tail:
                        new_computed_blocks = kv_mgr.truncate_computed_blocks(
                            new_computed_blocks, block_aligned_local
                        )
                        num_new_local_computed_tokens = block_aligned_local
                        num_external_computed_tokens = ext_tokens
                    elif partial_tail:
                        num_external_computed_tokens = 0
                        load_kv_async = False
                    else:
                        num_external_computed_tokens = ext_tokens
                    if hit_diverged and num_external_computed_tokens == 0:
                        (
                            new_computed_blocks,
                            num_new_local_computed_tokens,
                            request.shared_prefix_boundary,
                        ) = kv_mgr.get_computed_blocks(request, None)
                    connector_prefix_cache_queries = (
                        request.num_tokens - num_new_local_computed_tokens
                    )
                    connector_prefix_cache_hits = num_external_computed_tokens

                num_computed_tokens = num_new_local_computed_tokens + num_external_computed_tokens
                window_loaded = bool(
                    num_external_computed_tokens
                ) and self._load_restores_replay_window(request)
                if not window_loaded and 0 < num_computed_tokens <= prefix_replay_tokens:
                    new_computed_blocks = kv_mgr.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_external_computed_tokens = 0
                    connector_prefix_cache_hits = 0
                    num_computed_tokens = 0
                    load_kv_async = False

                if request.prefill_stats and request.num_preemptions <= 0:
                    request.prefill_stats.set(
                        num_prompt_tokens=request.num_prompt_tokens,
                        num_local_cached_tokens=num_new_local_computed_tokens,
                        num_external_cached_tokens=num_external_computed_tokens,
                    )
                self._set_kv_fetch_stage(
                    request, KV_FETCH_WAITING_TO_START if load_kv_async else None
                )
            else:
                new_computed_blocks = kv_mgr.empty_kv_cache_blocks
                num_new_local_computed_tokens = 0
                num_computed_tokens = request.num_computed_tokens

            num_replay_tokens = 0
            holding_full = (
                holding_cap > 0
                and len(self.kv_holding_waiting)
                + len(step_skipped_kv_holding)
                + len(step_started_kv_loads)
                >= holding_cap
            )
            if (
                (
                    load_kv_async
                    and (
                        num_async_kv_loads >= max_async_kv_loads
                        or holding_full
                        or not self._admits_inflight_kv_load()
                    )
                )
                or (loads_only and not load_kv_async)
                or (
                    not load_kv_async
                    and step_cap > 0
                    and request_queue is not self.kv_holding_waiting
                    and waiting_admitted >= step_cap
                )
            ):
                if request_queue is not self.async_kv_waiting:
                    break
                take_async_kv = False
                continue

            if load_kv_async:
                num_new_tokens = 0
            else:
                request_token_budget = min(token_budget, input_budget)
                if did_prefix_cache_lookup:
                    num_replay_tokens = self._mark_prefix_replay(
                        request, num_computed_tokens, window_loaded
                    )
                    num_computed_tokens -= num_replay_tokens
                num_new_tokens = request.num_tokens - num_computed_tokens
                if 0 < long_prefill_token_threshold < num_new_tokens:
                    num_new_tokens = long_prefill_token_threshold
                if not enable_chunked and num_new_tokens > request_token_budget:
                    break
                num_new_tokens = min(num_new_tokens, request_token_budget)
                num_new_tokens = self._reserve_prefill_lookahead(
                    request, num_computed_tokens, num_new_tokens
                )
                if num_new_tokens == 0:
                    skip_request(request_queue)
                    continue

            reserved_blocks = (
                self._inflight_prefill_reserved_blocks() + self._spec_decode_step_blocks
                if load_kv_async
                else 0
            )
            num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
            new_blocks = kv_mgr.allocate_slots(
                request,
                num_tokens_past_hit,
                num_new_computed_tokens=num_new_local_computed_tokens,
                new_computed_blocks=new_computed_blocks,
                num_lookahead_tokens=0,
                num_external_computed_tokens=num_external_computed_tokens,
                delay_cache_blocks=load_kv_async,
                skip_zeroing_group_ids=(
                    connector.get_loaded_kv_cache_group_ids(request)
                    if load_kv_async and connector is not None
                    else ()
                ),
                num_encoder_tokens=0,
                full_sequence_must_fit=self.scheduler_reserve_full_isl,
                reserved_blocks=reserved_blocks,
                has_scheduled_reqs=bool(self.running),
            )
            if new_blocks is None:
                break

            if connector is not None:
                defer_load = (
                    load_kv_async
                    and self.defer_async_loads
                    and self.sched_step_seq > self.processed_step_seq
                )
                if defer_load:
                    request.last_sched_seq = self.sched_step_seq
                    self.deferred_loads[request_id] = (
                        self.sched_step_seq,
                        num_external_computed_tokens,
                        connector_prefix_cache_queries,
                        connector_prefix_cache_hits,
                    )
                else:
                    connector.update_state_after_alloc(
                        request,
                        kv_mgr.get_blocks(request_id),
                        num_external_computed_tokens,
                    )
                if (
                    self.connector_prefix_cache_stats is not None
                    and connector_prefix_cache_queries != 0
                    and not defer_load
                ):
                    preempted = request.num_preemptions > 0
                    self.connector_prefix_cache_stats.record(
                        num_tokens=connector_prefix_cache_queries,
                        num_hits=connector_prefix_cache_hits,
                        preempted=preempted,
                        hits_by_source=(
                            connector.get_external_cache_hit_sources(
                                request, connector_prefix_cache_hits
                            )
                            if connector_prefix_cache_hits and not preempted
                            else None
                        ),
                    )
            if did_prefix_cache_lookup:
                kv_mgr.record_prefix_cache_stats(request, num_new_local_computed_tokens)

            if load_kv_async:
                request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                self._kv_transfer_req_ids.add(request_id)
                num_async_kv_loads += 1
                request.num_computed_tokens = num_computed_tokens
                self._reserve_parked(request)
                self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
                skip_request(request_queue)
                continue

            request = request_queue.pop_request()
            if request_queue is not self.kv_holding_waiting:
                waiting_admitted += 1
            self.deferred_waiting.discard(request)
            self.running.append(request)
            if num_external_computed_tokens > 0:
                has_sync_kv_loads = True
            if self.collect_stats:
                request.record_event(EngineCoreEventType.SCHEDULED, scheduled_timestamp)
            request.status = RequestStatus.RUNNING
            # Must precede NewRequestData.from_request, which reads request.num_computed_tokens.
            request.num_computed_tokens = num_computed_tokens
            scheduled_new_reqs.append(request)
            new_reqs_data.append(
                NewRequestData.from_request(
                    request,
                    kv_mgr.get_blocks(request_id).get_block_ids(),
                    request.prefill_token_ids,
                    uses_mrope=self.model_uses_mrope,
                )
            )
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens
            self._set_kv_fetch_stage(request, None)
            if (
                num_computed_tokens + num_new_tokens < request.num_tokens
                or request in self._parked_reservations
            ):
                self._inflight_prefills.add(request)
            self._unreserve_parked(request)

        if step_skipped_kv_holding:
            self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
        for request in step_started_kv_loads:
            self.kv_holding_waiting.add_request(request)
        if step_skipped_waiting:
            self.waiting.prepend_requests(step_skipped_waiting)
        if step_skipped_async_kv:
            self.async_kv_waiting.prepend_requests(step_skipped_async_kv)

        _, num_waiting_after = self.get_request_counts()
        self.prefill_capacity_bound = num_waiting_after > len(self.deferred_waiting)
        return scheduled_new_reqs, new_reqs_data, has_sync_kv_loads, token_budget, input_budget

    def plain(self, output: SchedulerOutput, result: ModelRunnerOutput) -> bool:
        """Whether the step's `result` carries nothing past sampled tokens and the KV connector's
        finished transfers, and the scheduler takes no step's performance metrics."""
        connected = result.kv_connector_output
        metrics = self.perf_metrics
        return not (
            output.scheduled_spec_decode_tokens
            or result.logprobs
            or result.pooler_output
            or result.prompt_logprobs_dict
            or result.prompt_token_id_logprobs_dict
            or self.return_sampling_mask
            or self.is_mm_encoder_only
            or self.aux_output_connector is not None
            or (metrics and metrics.is_enabled())
            or (connected and (connected.failed_recving or connected.invalid_block_ids))
        )

    @override
    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        if not self.plain(scheduler_output, model_runner_output):
            return super().update_from_output(scheduler_output, model_runner_output)
        # Every device write of this and earlier steps ended: deferred frees return their blocks.
        if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
            self.processed_step_seq += 1
            self._drain_deferred_frees()
        sampled = model_runner_output.sampled_token_ids
        mro_req_ids = model_runner_output.req_ids
        num_sched = scheduler_output.num_scheduled_tokens
        aligned = bool(sampled) and len(mro_req_ids) == len(num_sched)
        indices: dict[str, int] | None = (
            None if aligned else {req_id: i for i, req_id in enumerate(mro_req_ids)}
        )
        nans = model_runner_output.num_nans_in_logits
        requests_get = self.requests.get
        accept = self.structured_output_manager.accept_tokens
        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        stopped_running: set[Request] = set()
        stopped_preempted: set[Request] = set()
        running_status = RequestStatus.RUNNING
        finished_stopped = RequestStatus.FINISHED_STOPPED
        finished_len = RequestStatus.FINISHED_LENGTH_CAPPED
        max_model_len = self.max_model_len
        hash_block_size = self.hash_block_size
        has_nans = bool(nans)
        eco_cls = EngineCoreOutput
        kv_mgr: Any = self.kv_cache_manager  # pyright: ignore[reportExplicitAny]
        advance_cached = getattr(kv_mgr, "advance_cached", kv_mgr.cache_blocks)
        kv_rounding: int | None = getattr(kv_mgr, "rounding", None)
        fast_kv = (
            kv_rounding is not None and hasattr(kv_mgr, "cached") and hasattr(kv_mgr, "rounded")
        )
        kv_cached: Any = None  # pyright: ignore[reportExplicitAny]
        kv_rounded: Any = None  # pyright: ignore[reportExplicitAny]
        kv_cached_get: Any = None  # pyright: ignore[reportExplicitAny]
        kv_rounded_get: Any = None  # pyright: ignore[reportExplicitAny]
        kv_rows_active = False
        kv_non_unit: Any = None  # pyright: ignore[reportExplicitAny]
        kv_has_non_unit = False
        kv_taken: Any = None  # pyright: ignore[reportExplicitAny]
        kv_stale: Any = None  # pyright: ignore[reportExplicitAny]
        kv_round_mask = 0
        kv_cache_blocks = kv_mgr.cache_blocks
        if fast_kv:
            assert kv_rounding is not None
            kv_cached = kv_mgr.cached
            kv_rounded = kv_mgr.rounded
            kv_cached_get = kv_cached.get
            kv_rounded_get = kv_rounded.get
            kv_rows_active = kv_mgr.rows is not None
            kv_non_unit = getattr(kv_mgr, "non_unit", None)
            kv_has_non_unit = kv_non_unit is not None
            kv_taken = kv_mgr.taken
            kv_stale = kv_mgr.stale
            kv_round_mask = (
                ~(kv_rounding - 1) if kv_rounding and (kv_rounding & (kv_rounding - 1)) == 0 else 0
            )
        kv_advanced = False
        last_client = -1
        out_append: Any = None  # pyright: ignore[reportExplicitAny]
        len_fn = len
        frontiers_map = getattr(kv_mgr, "frontiers", None)
        kv_frontiers_get = frontiers_map.get if frontiers_map is not None else None
        is_mm = self.scheduler_config.is_multimodal_model
        last_params = None
        eos_id = None
        stop_ids = None
        rep_det = None
        min_toks = 0

        if aligned and fast_kv and kv_frontiers_get is not None and not has_nans and not is_mm:
            assert kv_rounding is not None
            kv_no_non_unit = not kv_has_non_unit
            kv_check_nu = bool(kv_non_unit)
            kv_round_rem = kv_rounding - 1 if kv_round_mask else 0
            step_cache: (
                dict[
                    int,
                    tuple[list[str], list[Request], list[Any], list[int] | None],  # pyright: ignore[reportExplicitAny]
                ]
                | None
            ) = getattr(self, "_step_fast_cache", None)
            cached_step = step_cache.pop(id(scheduler_output), None) if step_cache else None
            if cached_step is not None and len_fn(cached_step[0]) == len_fn(mro_req_ids):
                c_rids, c_reqs, c_quiets, c_sched = cached_step
                if c_sched is None and kv_round_mask and c_rids == mro_req_ids:
                    for req_id, request, quiet, tokens in zip(
                        c_rids, c_reqs, c_quiets, sampled, strict=True
                    ):
                        status = request.status
                        if (
                            status is running_status
                            and request.num_stale_output_tokens == 0
                            and len_fn(tokens) == 1
                            and request.structured_output_request is None
                        ):
                            fq = quiet.frontiers
                            frontier = fq.popleft() if fq else -1
                            request.num_in_flight_tokens -= 1
                            tok = tokens[0]
                            out_toks = request._output_token_ids  # pyright: ignore[reportPrivateUsage]
                            all_toks = request._all_token_ids  # pyright: ignore[reportPrivateUsage]
                            out_toks.append(tok)
                            all_toks.append(tok)
                            n_all = len_fn(all_toks)
                            if (
                                (n_all & kv_round_rem) == 0
                                and request._block_hasher is not None  # pyright: ignore[reportPrivateUsage]
                                and n_all >= (len_fn(request.block_hashes) + 1) * hash_block_size
                            ):
                                request.update_block_hashes()
                            params = request.sampling_params
                            if params is not last_params:
                                assert params is not None
                                last_params = params
                                eos_id = params.eos_token_id
                                stop_ids = params.stop_token_ids
                                rep_det = params.repetition_detection
                                min_toks = params.min_tokens
                            stopped = False
                            if tok == eos_id:
                                request.status, stopped = finished_stopped, True
                            elif stop_ids and tok in stop_ids:
                                request.status, request.stop_reason, stopped = (
                                    finished_stopped,
                                    tok,
                                    True,
                                )
                            elif n_all >= max_model_len or len_fn(out_toks) >= request.max_tokens:
                                request.status, stopped = finished_len, True
                            elif (
                                rep_det is not None
                                and len_fn(out_toks) >= min_toks
                                and check_sequence_repetition(request.output_token_ids, rep_det)
                            ):
                                request.status, request.stop_reason, stopped = (
                                    RequestStatus.FINISHED_REPETITION,
                                    "repetition_detected",
                                    True,
                                )
                            placeholders = request.num_output_placeholders - 1
                            request.num_output_placeholders = placeholders
                            adv_to = request.num_computed_tokens - placeholders
                            if frontier > adv_to:
                                adv_to = frontier
                            cached_val = quiet.cached
                            if adv_to > cached_val:
                                if (
                                    adv_to & kv_round_mask
                                ) <= quiet.rounded and cached_val >= request.num_prompt_tokens:
                                    if kv_rows_active and (
                                        kv_no_non_unit
                                        or (kv_check_nu and req_id in kv_non_unit)
                                        or req_id not in kv_taken
                                    ):
                                        kv_stale.add(req_id)
                                    quiet.cached = adv_to
                                    kv_cached[req_id] = adv_to
                                    kv_advanced = True
                                else:
                                    if (
                                        request._block_hasher is not None  # pyright: ignore[reportPrivateUsage]
                                        and n_all
                                        >= (len_fn(request.block_hashes) + 1) * hash_block_size
                                    ):
                                        request.update_block_hashes()
                                    kv_cache_blocks(request, adv_to)
                            if (
                                not stopped
                                and request.prefill_stats is None
                                and not request.events
                                and request.trace_headers is None
                                and request.num_nans_in_logits == 0
                            ):
                                cidx = request.client_index
                                if cidx != last_client:
                                    last_client = cidx
                                    out_append = outputs[cidx].append
                                out_append(eco_cls(req_id, tokens))
                                continue
                            if (
                                stopped
                                and request._block_hasher is not None  # pyright: ignore[reportPrivateUsage]
                                and n_all >= (len_fn(request.block_hashes) + 1) * hash_block_size
                            ):
                                request.update_block_hashes()
                            kv_transfer_params = ec_transfer_params = prefill_stats = None
                        else:
                            if status is not running_status and requests_get(req_id) is None:
                                continue
                            fq = quiet.frontiers
                            frontier = fq.popleft() if fq else -1
                            request.num_in_flight_tokens -= 1
                            stale = request.num_stale_output_tokens > 0
                            if stale:
                                request.num_stale_output_tokens -= 1
                                assert request.num_stale_output_tokens >= 0
                            if frontier >= 0 and frontier > quiet.cached:
                                if (
                                    frontier & kv_round_mask
                                ) <= quiet.rounded and quiet.cached >= request.num_prompt_tokens:
                                    if kv_rows_active and (
                                        kv_no_non_unit
                                        or (kv_check_nu and req_id in kv_non_unit)
                                        or req_id not in kv_taken
                                    ):
                                        kv_stale.add(req_id)
                                    quiet.cached = frontier
                                    kv_cached[req_id] = frontier
                                    kv_advanced = True
                                else:
                                    if (
                                        request._block_hasher is not None  # pyright: ignore[reportPrivateUsage]
                                        and len_fn(request._all_token_ids)  # pyright: ignore[reportPrivateUsage]
                                        >= (len_fn(request.block_hashes) + 1) * hash_block_size
                                    ):
                                        request.update_block_hashes()
                                    kv_cache_blocks(request, frontier)
                            if (status is not running_status and request.is_finished()) or (
                                stale and request.drop_stale_output
                            ):
                                continue
                            stopped = False
                            kv_transfer_params = ec_transfer_params = prefill_stats = None
                            if tokens:
                                tokens, stopped = self._update_request_with_output(
                                    request, tokens, is_stale=stale
                                )
                                if request.structured_output_request is not None and not accept(
                                    request, tokens
                                ):
                                    logger.error(
                                        "Unexpected: grammar rejected tokens %s for request %s. "
                                        + "Terminating request.",
                                        tokens,
                                        req_id,
                                    )
                                    request.status = RequestStatus.FINISHED_ERROR
                                    request.resumable = False
                                    stopped = True
                        emits = bool(tokens or stopped)
                        if emits and request.prefill_stats is not None:
                            prefill_stats = request.take_prefill_stats()
                            if prefill_stats is not None:
                                prefill_stats.finalize(kv_mgr.estimate_cached_tokens(request))
                        finish_reason = None
                        if stopped:
                            finish_reason = request.get_finished_reason()
                            if self._handle_stopped_request(request):
                                kv_transfer_params, ec_transfer_params = self._free_request(request)
                                if (
                                    prefill_stats is not None
                                    and kv_transfer_params is not None
                                    and kv_transfer_params.get("do_remote_prefill")
                                ):
                                    kv_transfer_params["remote_prefill_cached_tokens"] = (
                                        prefill_stats.num_cached_tokens
                                    )
                            if status is running_status:
                                stopped_running.add(request)
                            else:
                                stopped_preempted.add(request)
                        if emits:
                            cidx = request.client_index
                            if cidx != last_client:
                                last_client = cidx
                                out_append = outputs[cidx].append
                            if (
                                finish_reason is None
                                and request.stop_reason is None
                                and not request.events
                                and prefill_stats is None
                                and kv_transfer_params is None
                                and ec_transfer_params is None
                                and request.trace_headers is None
                                and request.num_nans_in_logits == 0
                            ):
                                out_append(eco_cls(req_id, tokens))
                            else:
                                out_append(
                                    eco_cls(
                                        request_id=req_id,
                                        new_token_ids=tokens,
                                        finish_reason=finish_reason,
                                        stop_reason=request.stop_reason,
                                        events=request.take_events() if request.events else None,
                                        prefill_stats=prefill_stats,
                                        spec_decode_metrics=(
                                            request.spec_decode_metrics
                                            if finish_reason is not None
                                            else None
                                        ),
                                        kv_transfer_params=kv_transfer_params,
                                        ec_transfer_params=ec_transfer_params,
                                        trace_headers=request.trace_headers,
                                        num_nans_in_logits=request.num_nans_in_logits,
                                    )
                                )
                    if kv_advanced:
                        kv_mgr.searched = None
                    return self.outputs(
                        model_runner_output, outputs, stopped_running, stopped_preempted
                    )

                if c_sched is not None:
                    for req_id, request, quiet, scheduled, mro_rid, mro_toks in zip(
                        c_rids, c_reqs, c_quiets, c_sched, mro_req_ids, sampled, strict=True
                    ):
                        status = request.status
                        if status is not running_status and requests_get(req_id) is None:
                            continue
                        fq = quiet.frontiers if quiet is not None else kv_frontiers_get(req_id)
                        frontier = fq.popleft() if fq else -1
                        request.num_in_flight_tokens -= scheduled
                        stale = request.num_stale_output_tokens > 0
                        if stale:
                            request.num_stale_output_tokens -= scheduled
                            assert request.num_stale_output_tokens >= 0
                        if (status is not running_status and request.is_finished()) or (
                            stale and request.drop_stale_output
                        ):
                            if frontier >= 0:
                                cached_val = (
                                    quiet.cached if quiet is not None else kv_cached_get(req_id, -1)
                                )
                                if frontier > cached_val:
                                    rnd = (
                                        frontier & kv_round_mask
                                        if kv_round_mask
                                        else frontier - (frontier % kv_rounding)
                                    )
                                    rnd_lim = (
                                        quiet.rounded
                                        if quiet is not None
                                        else kv_rounded_get(req_id, -1)
                                    )
                                    if rnd <= rnd_lim and not (
                                        cached_val < request.num_prompt_tokens <= frontier
                                    ):
                                        if kv_rows_active and (
                                            kv_no_non_unit
                                            or (kv_check_nu and req_id in kv_non_unit)
                                            or req_id not in kv_taken
                                        ):
                                            kv_stale.add(req_id)
                                        if quiet is not None:
                                            quiet.cached = frontier
                                        kv_cached[req_id] = frontier
                                        kv_advanced = True
                                    else:
                                        if (
                                            request._block_hasher is not None
                                            and len_fn(request._all_token_ids)
                                            >= (len_fn(request.block_hashes) + 1) * hash_block_size
                                        ):
                                            request.update_block_hashes()
                                        kv_cache_blocks(request, frontier)
                            continue
                        if aligned:
                            if mro_rid == req_id:
                                tokens = mro_toks
                            else:
                                aligned = False
                                indices = {rid: i for i, rid in enumerate(mro_req_ids)}
                                tokens = sampled[indices[req_id]]
                        else:
                            tokens = sampled[indices[req_id]] if indices is not None else []
                        if (
                            tokens
                            and len_fn(tokens) == 1
                            and not stale
                            and request.structured_output_request is None
                        ):
                            tok = tokens[0]
                            out_toks = request._output_token_ids
                            all_toks = request._all_token_ids
                            out_toks.append(tok)
                            all_toks.append(tok)
                            n_all = len_fn(all_toks)
                            if (
                                request._block_hasher is not None
                                and (
                                    (kv_round_mask and (n_all & kv_round_rem) == 0)
                                    or (not kv_round_mask and n_all % kv_rounding == 0)
                                )
                                and n_all >= (len_fn(request.block_hashes) + 1) * hash_block_size
                            ):
                                request.update_block_hashes()
                            params = request.sampling_params
                            if params is not last_params:
                                assert params is not None
                                last_params = params
                                eos_id = params.eos_token_id
                                stop_ids = params.stop_token_ids
                                rep_det = params.repetition_detection
                                min_toks = params.min_tokens
                            stopped = False
                            if tok == eos_id:
                                request.status, stopped = finished_stopped, True
                            elif stop_ids and tok in stop_ids:
                                request.status, request.stop_reason, stopped = (
                                    finished_stopped,
                                    tok,
                                    True,
                                )
                            elif n_all >= max_model_len or len_fn(out_toks) >= request.max_tokens:
                                request.status, stopped = finished_len, True
                            elif (
                                rep_det is not None
                                and len_fn(out_toks) >= min_toks
                                and check_sequence_repetition(request.output_token_ids, rep_det)
                            ):
                                request.status, request.stop_reason, stopped = (
                                    RequestStatus.FINISHED_REPETITION,
                                    "repetition_detected",
                                    True,
                                )
                            placeholders = request.num_output_placeholders - 1
                            request.num_output_placeholders = placeholders
                            adv_to = (
                                request.num_computed_tokens - placeholders
                                if status is running_status
                                else -1
                            )
                            if frontier > adv_to:
                                adv_to = frontier
                            if adv_to >= 0:
                                cached_val = (
                                    quiet.cached if quiet is not None else kv_cached_get(req_id, -1)
                                )
                                if adv_to > cached_val:
                                    rnd = (
                                        adv_to & kv_round_mask
                                        if kv_round_mask
                                        else adv_to - (adv_to % kv_rounding)
                                    )
                                    rnd_lim = (
                                        quiet.rounded
                                        if quiet is not None
                                        else kv_rounded_get(req_id, -1)
                                    )
                                    if rnd <= rnd_lim and not (
                                        cached_val < request.num_prompt_tokens <= adv_to
                                    ):
                                        if kv_rows_active and (
                                            kv_no_non_unit
                                            or (kv_check_nu and req_id in kv_non_unit)
                                            or req_id not in kv_taken
                                        ):
                                            kv_stale.add(req_id)
                                        if quiet is not None:
                                            quiet.cached = adv_to
                                        kv_cached[req_id] = adv_to
                                        kv_advanced = True
                                    else:
                                        if (
                                            request._block_hasher is not None
                                            and n_all
                                            >= (len_fn(request.block_hashes) + 1) * hash_block_size
                                        ):
                                            request.update_block_hashes()
                                        kv_cache_blocks(request, adv_to)
                            if (
                                not stopped
                                and request.prefill_stats is None
                                and request.stop_reason is None
                                and not request.events
                                and request.trace_headers is None
                                and request.num_nans_in_logits == 0
                            ):
                                cidx = request.client_index
                                if cidx != last_client:
                                    last_client = cidx
                                    out_append = outputs[cidx].append
                                out_append(eco_cls(req_id, tokens))
                                continue
                            if (
                                stopped
                                and request._block_hasher is not None
                                and n_all >= (len_fn(request.block_hashes) + 1) * hash_block_size
                            ):
                                request.update_block_hashes()
                            kv_transfer_params = ec_transfer_params = prefill_stats = None
                        else:
                            if frontier >= 0:
                                cached_val = (
                                    quiet.cached if quiet is not None else kv_cached_get(req_id, -1)
                                )
                                if frontier > cached_val:
                                    rnd = (
                                        frontier & kv_round_mask
                                        if kv_round_mask
                                        else frontier - (frontier % kv_rounding)
                                    )
                                    rnd_lim = (
                                        quiet.rounded
                                        if quiet is not None
                                        else kv_rounded_get(req_id, -1)
                                    )
                                    if rnd <= rnd_lim and not (
                                        cached_val < request.num_prompt_tokens <= frontier
                                    ):
                                        if kv_rows_active and (
                                            kv_no_non_unit
                                            or (kv_check_nu and req_id in kv_non_unit)
                                            or req_id not in kv_taken
                                        ):
                                            kv_stale.add(req_id)
                                        if quiet is not None:
                                            quiet.cached = frontier
                                        kv_cached[req_id] = frontier
                                        kv_advanced = True
                                    else:
                                        if (
                                            request._block_hasher is not None
                                            and len_fn(request._all_token_ids)
                                            >= (len_fn(request.block_hashes) + 1) * hash_block_size
                                        ):
                                            request.update_block_hashes()
                                        kv_cache_blocks(request, frontier)
                            stopped = False
                            kv_transfer_params = ec_transfer_params = prefill_stats = None
                            if tokens:
                                tokens, stopped = self._update_request_with_output(
                                    request, tokens, is_stale=stale
                                )
                                if request.structured_output_request is not None and not accept(
                                    request, tokens
                                ):
                                    logger.error(
                                        "Unexpected: grammar rejected tokens %s for request %s. "
                                        + "Terminating request.",
                                        tokens,
                                        req_id,
                                    )
                                    request.status = RequestStatus.FINISHED_ERROR
                                    request.resumable = False
                                    stopped = True
                        emits = bool(tokens or stopped)
                        if emits and request.prefill_stats is not None:
                            prefill_stats = request.take_prefill_stats()
                            if prefill_stats is not None:
                                prefill_stats.finalize(kv_mgr.estimate_cached_tokens(request))
                        finish_reason = None
                        if stopped:
                            finish_reason = request.get_finished_reason()
                            if self._handle_stopped_request(request):
                                kv_transfer_params, ec_transfer_params = self._free_request(request)
                                if (
                                    prefill_stats is not None
                                    and kv_transfer_params is not None
                                    and kv_transfer_params.get("do_remote_prefill")
                                ):
                                    kv_transfer_params["remote_prefill_cached_tokens"] = (
                                        prefill_stats.num_cached_tokens
                                    )
                            if status is running_status:
                                stopped_running.add(request)
                            else:
                                stopped_preempted.add(request)
                        if emits:
                            cidx = request.client_index
                            if cidx != last_client:
                                last_client = cidx
                                out_append = outputs[cidx].append
                            if (
                                finish_reason is None
                                and request.stop_reason is None
                                and not request.events
                                and prefill_stats is None
                                and kv_transfer_params is None
                                and ec_transfer_params is None
                                and request.trace_headers is None
                                and request.num_nans_in_logits == 0
                            ):
                                out_append(eco_cls(req_id, tokens))
                            else:
                                out_append(
                                    eco_cls(
                                        request_id=req_id,
                                        new_token_ids=tokens,
                                        finish_reason=finish_reason,
                                        stop_reason=request.stop_reason,
                                        events=request.take_events() if request.events else None,
                                        prefill_stats=prefill_stats,
                                        spec_decode_metrics=(
                                            request.spec_decode_metrics
                                            if finish_reason is not None
                                            else None
                                        ),
                                        kv_transfer_params=kv_transfer_params,
                                        ec_transfer_params=ec_transfer_params,
                                        trace_headers=request.trace_headers,
                                        num_nans_in_logits=request.num_nans_in_logits,
                                    )
                                )
                    if kv_advanced:
                        kv_mgr.searched = None
                    return self.outputs(
                        model_runner_output, outputs, stopped_running, stopped_preempted
                    )

            num_sched_get = num_sched.__getitem__
            for req_id, mro_rid, mro_toks in zip(num_sched, mro_req_ids, sampled, strict=True):
                request = requests_get(req_id)
                if request is None:
                    continue
                scheduled = num_sched_get(req_id)
                frontier = -1
                if frontiers := kv_frontiers_get(req_id):
                    frontier = frontiers.popleft()
                    cached_val = kv_cached_get(req_id, -1)
                    if frontier > cached_val:
                        rnd = (
                            frontier & kv_round_mask
                            if kv_round_mask
                            else frontier - (frontier % kv_rounding)
                        )
                        if rnd <= kv_rounded_get(req_id, -1) and not (
                            cached_val < request.num_prompt_tokens <= frontier
                        ):
                            if kv_rows_active and (
                                kv_no_non_unit
                                or (kv_check_nu and req_id in kv_non_unit)
                                or req_id not in kv_taken
                            ):
                                kv_stale.add(req_id)
                            kv_cached[req_id] = frontier
                            kv_advanced = True
                        else:
                            kv_cache_blocks(request, frontier)
                request.num_in_flight_tokens -= scheduled
                stale = request.num_stale_output_tokens > 0
                if stale:
                    request.num_stale_output_tokens -= scheduled
                    assert request.num_stale_output_tokens >= 0
                status = request.status
                if (status is not running_status and request.is_finished()) or (
                    stale and request.drop_stale_output
                ):
                    continue
                if aligned:
                    if mro_rid == req_id:
                        tokens = mro_toks
                    else:
                        aligned = False
                        indices = {rid: i for i, rid in enumerate(mro_req_ids)}
                        tokens = sampled[indices[req_id]]
                else:
                    tokens = sampled[indices[req_id]] if indices is not None else []
                if (
                    tokens
                    and len_fn(tokens) == 1
                    and not stale
                    and request.structured_output_request is None
                ):
                    tok = tokens[0]
                    out_toks = request._output_token_ids  # pyright: ignore[reportPrivateUsage]
                    all_toks = request._all_token_ids  # pyright: ignore[reportPrivateUsage]
                    out_toks.append(tok)
                    all_toks.append(tok)
                    n_all = len_fn(all_toks)
                    if (
                        request._block_hasher is not None  # pyright: ignore[reportPrivateUsage]
                        and n_all >= (len_fn(request.block_hashes) + 1) * hash_block_size
                    ):
                        request.update_block_hashes()
                    params = request.sampling_params
                    if params is not last_params:
                        assert params is not None
                        last_params = params
                        eos_id = params.eos_token_id
                        stop_ids = params.stop_token_ids
                        rep_det = params.repetition_detection
                        min_toks = params.min_tokens
                    stopped = False
                    if tok == eos_id:
                        request.status, stopped = finished_stopped, True
                    elif stop_ids and tok in stop_ids:
                        request.status, request.stop_reason, stopped = (
                            finished_stopped,
                            tok,
                            True,
                        )
                    elif n_all >= max_model_len or len_fn(out_toks) >= request.max_tokens:
                        request.status, stopped = finished_len, True
                    elif (
                        rep_det is not None
                        and len_fn(out_toks) >= min_toks
                        and check_sequence_repetition(request.output_token_ids, rep_det)
                    ):
                        request.status, request.stop_reason, stopped = (
                            RequestStatus.FINISHED_REPETITION,
                            "repetition_detected",
                            True,
                        )
                    placeholders = request.num_output_placeholders - 1
                    request.num_output_placeholders = placeholders
                    if status is running_status:
                        target = request.num_computed_tokens - placeholders
                        if target > frontier:
                            cached_val = kv_cached_get(req_id, -1)
                            if target > cached_val:
                                rounded = (
                                    target & kv_round_mask
                                    if kv_round_mask
                                    else target - (target % kv_rounding)
                                )
                                if rounded <= kv_rounded_get(req_id, -1) and not (
                                    cached_val < request.num_prompt_tokens <= target
                                ):
                                    if kv_rows_active and (
                                        kv_no_non_unit
                                        or (kv_check_nu and req_id in kv_non_unit)
                                        or req_id not in kv_taken
                                    ):
                                        kv_stale.add(req_id)
                                    kv_cached[req_id] = target
                                    kv_advanced = True
                                else:
                                    kv_cache_blocks(request, target)
                    if (
                        not stopped
                        and request.prefill_stats is None
                        and request.stop_reason is None
                        and not request.events
                        and request.trace_headers is None
                        and request.num_nans_in_logits == 0
                    ):
                        cidx = request.client_index
                        if cidx != last_client:
                            last_client = cidx
                            out_append = outputs[cidx].append
                        out_append(eco_cls(req_id, tokens))
                        continue
                    kv_transfer_params = ec_transfer_params = prefill_stats = None
                else:
                    stopped = False
                    kv_transfer_params = ec_transfer_params = prefill_stats = None
                    if tokens:
                        tokens, stopped = self._update_request_with_output(
                            request, tokens, is_stale=stale
                        )
                        if request.structured_output_request is not None and not accept(
                            request, tokens
                        ):
                            logger.error(
                                "Unexpected: grammar rejected tokens %s for request %s. "
                                + "Terminating request.",
                                tokens,
                                req_id,
                            )
                            request.status = RequestStatus.FINISHED_ERROR
                            request.resumable = False
                            stopped = True
                emits = bool(tokens or stopped)
                if emits and request.prefill_stats is not None:
                    prefill_stats = request.take_prefill_stats()
                    if prefill_stats is not None:
                        prefill_stats.finalize(kv_mgr.estimate_cached_tokens(request))
                finish_reason = None
                if stopped:
                    finish_reason = request.get_finished_reason()
                    if self._handle_stopped_request(request):
                        kv_transfer_params, ec_transfer_params = self._free_request(request)
                        if (
                            prefill_stats is not None
                            and kv_transfer_params is not None
                            and kv_transfer_params.get("do_remote_prefill")
                        ):
                            kv_transfer_params["remote_prefill_cached_tokens"] = (
                                prefill_stats.num_cached_tokens
                            )
                    if status is running_status:
                        stopped_running.add(request)
                    else:
                        stopped_preempted.add(request)
                if emits:
                    cidx = request.client_index
                    if cidx != last_client:
                        last_client = cidx
                        out_append = outputs[cidx].append
                    if (
                        finish_reason is None
                        and request.stop_reason is None
                        and not request.events
                        and prefill_stats is None
                        and kv_transfer_params is None
                        and ec_transfer_params is None
                        and request.trace_headers is None
                        and request.num_nans_in_logits == 0
                    ):
                        out_append(eco_cls(req_id, tokens))
                    else:
                        out_append(
                            eco_cls(
                                request_id=req_id,
                                new_token_ids=tokens,
                                finish_reason=finish_reason,
                                stop_reason=request.stop_reason,
                                events=request.take_events() if request.events else None,
                                prefill_stats=prefill_stats,
                                spec_decode_metrics=(
                                    request.spec_decode_metrics
                                    if finish_reason is not None
                                    else None
                                ),
                                kv_transfer_params=kv_transfer_params,
                                ec_transfer_params=ec_transfer_params,
                                trace_headers=request.trace_headers,
                                num_nans_in_logits=request.num_nans_in_logits,
                            )
                        )
            if kv_advanced:
                kv_mgr.searched = None
            return self.outputs(model_runner_output, outputs, stopped_running, stopped_preempted)

        for pos, (req_id, scheduled) in enumerate(num_sched.items()):
            request = requests_get(req_id)
            if request is None:
                continue
            frontier = -1
            if kv_frontiers_get is not None and (frontiers := kv_frontiers_get(req_id)):
                frontier = frontiers.popleft()
                if fast_kv:
                    assert kv_rounding is not None
                    cached_val = kv_cached_get(req_id, -1)
                    if frontier > cached_val:
                        rnd = (
                            frontier & kv_round_mask
                            if kv_round_mask
                            else frontier - (frontier % kv_rounding)
                        )
                        if rnd <= kv_rounded_get(req_id, -1) and not (
                            cached_val < request.num_prompt_tokens <= frontier
                        ):
                            if kv_rows_active and (
                                not kv_has_non_unit
                                or req_id in kv_non_unit
                                or req_id not in kv_taken
                            ):
                                kv_stale.add(req_id)
                            kv_cached[req_id] = frontier
                            kv_advanced = True
                        else:
                            kv_cache_blocks(request, frontier)
                else:
                    advance_cached(request, frontier)
            request.num_in_flight_tokens -= scheduled
            stale = request.num_stale_output_tokens > 0
            if stale:
                request.num_stale_output_tokens -= scheduled
                assert request.num_stale_output_tokens >= 0
            status = request.status
            if (status is not running_status and request.is_finished()) or (
                stale and request.drop_stale_output
            ):
                continue
            if aligned:
                if mro_req_ids[pos] == req_id:
                    tokens = sampled[pos]
                else:
                    aligned = False
                    indices = {rid: i for i, rid in enumerate(mro_req_ids)}
                    tokens = sampled[indices[req_id]]
            else:
                index = indices.get(req_id) if indices is not None else None
                tokens = sampled[index] if index is not None and sampled else []
            if is_mm and request.mm_features:
                self._free_encoder_inputs(request)
            stopped = False
            kv_transfer_params = ec_transfer_params = prefill_stats = None
            if tokens:
                if len_fn(tokens) == 1 and not stale and request.structured_output_request is None:
                    tok = tokens[0]
                    out_toks = request._output_token_ids  # pyright: ignore[reportPrivateUsage]
                    all_toks = request._all_token_ids  # pyright: ignore[reportPrivateUsage]
                    out_toks.append(tok)
                    all_toks.append(tok)
                    n_all = len_fn(all_toks)
                    if (
                        request._block_hasher is not None  # pyright: ignore[reportPrivateUsage]
                        and n_all >= (len_fn(request.block_hashes) + 1) * hash_block_size
                    ):
                        request.update_block_hashes()
                    params = request.sampling_params
                    if params is not last_params:
                        assert params is not None
                        last_params = params
                        eos_id = params.eos_token_id
                        stop_ids = params.stop_token_ids
                        rep_det = params.repetition_detection
                        min_toks = params.min_tokens
                    if tok == eos_id:
                        request.status, stopped = finished_stopped, True
                    elif stop_ids and tok in stop_ids:
                        request.status, request.stop_reason, stopped = (
                            finished_stopped,
                            tok,
                            True,
                        )
                    elif n_all >= max_model_len or len_fn(out_toks) >= request.max_tokens:
                        request.status, stopped = finished_len, True
                    elif (
                        rep_det is not None
                        and len_fn(out_toks) >= min_toks
                        and check_sequence_repetition(request.output_token_ids, rep_det)
                    ):
                        request.status, request.stop_reason, stopped = (
                            RequestStatus.FINISHED_REPETITION,
                            "repetition_detected",
                            True,
                        )
                    placeholders = request.num_output_placeholders - 1
                    request.num_output_placeholders = placeholders
                    if status is running_status:
                        target = request.num_computed_tokens - placeholders
                        if target > frontier:
                            if fast_kv:
                                assert kv_rounding is not None
                                cached_val = kv_cached_get(req_id, -1)
                                if target > cached_val:
                                    rounded = (
                                        target & kv_round_mask
                                        if kv_round_mask
                                        else target - (target % kv_rounding)
                                    )
                                    if rounded <= kv_rounded_get(req_id, -1) and not (
                                        cached_val < request.num_prompt_tokens <= target
                                    ):
                                        if kv_rows_active and (
                                            not kv_has_non_unit
                                            or req_id in kv_non_unit
                                            or req_id not in kv_taken
                                        ):
                                            kv_stale.add(req_id)
                                        kv_cached[req_id] = target
                                        kv_advanced = True
                                    else:
                                        kv_cache_blocks(request, target)
                            else:
                                kv_cache_blocks(request, target)
                else:
                    tokens, stopped = self._update_request_with_output(
                        request, tokens, is_stale=stale
                    )
                    if request.structured_output_request is not None and not accept(
                        request, tokens
                    ):
                        logger.error(
                            "Unexpected: grammar rejected tokens %s for request %s. "
                            + "Terminating request.",
                            tokens,
                            req_id,
                        )
                        request.status = RequestStatus.FINISHED_ERROR
                        request.resumable = False
                        stopped = True
            emits = bool(tokens or stopped)
            if emits and request.prefill_stats is not None:
                prefill_stats = request.take_prefill_stats()
                if prefill_stats is not None:
                    prefill_stats.finalize(kv_mgr.estimate_cached_tokens(request))
            finish_reason = None
            if stopped:
                finish_reason = request.get_finished_reason()
                if self._handle_stopped_request(request):
                    kv_transfer_params, ec_transfer_params = self._free_request(request)
                    if (
                        prefill_stats is not None
                        and kv_transfer_params is not None
                        and kv_transfer_params.get("do_remote_prefill")
                    ):
                        kv_transfer_params["remote_prefill_cached_tokens"] = (
                            prefill_stats.num_cached_tokens
                        )
                if status is running_status:
                    stopped_running.add(request)
                else:
                    stopped_preempted.add(request)
            if has_nans and req_id in nans:
                request.num_nans_in_logits = nans[req_id]
            if emits:
                cidx = request.client_index
                if cidx != last_client:
                    last_client = cidx
                    out_append = outputs[cidx].append
                if (
                    finish_reason is None
                    and request.stop_reason is None
                    and not request.events
                    and prefill_stats is None
                    and kv_transfer_params is None
                    and ec_transfer_params is None
                    and request.trace_headers is None
                    and request.num_nans_in_logits == 0
                ):
                    out_append(eco_cls(req_id, tokens))
                else:
                    out_append(
                        eco_cls(
                            request_id=req_id,
                            new_token_ids=tokens,
                            finish_reason=finish_reason,
                            stop_reason=request.stop_reason,
                            events=request.take_events() if request.events else None,
                            prefill_stats=prefill_stats,
                            spec_decode_metrics=(
                                request.spec_decode_metrics if finish_reason is not None else None
                            ),
                            kv_transfer_params=kv_transfer_params,
                            ec_transfer_params=ec_transfer_params,
                            trace_headers=request.trace_headers,
                            num_nans_in_logits=request.num_nans_in_logits,
                        )
                    )
        if kv_advanced:
            kv_mgr.searched = None
        return self.outputs(model_runner_output, outputs, stopped_running, stopped_preempted)

    def outputs(
        self,
        model_runner_output: ModelRunnerOutput,
        outputs: dict[int, list[EngineCoreOutput]],
        stopped_running: set[Request],
        stopped_preempted: set[Request],
    ) -> dict[int, EngineCoreOutputs]:
        """vLLM's step end past its per-request loop: the stopped requests leave their queues,
        the connectors take the step's output, and each client takes its outputs and stats."""
        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output
        if stopped_running:
            self.running = remove_all(self.running, stopped_running)
        if stopped_preempted:
            self.waiting.remove_requests(stopped_preempted)
            self.kv_holding_waiting.remove_requests(stopped_preempted)
            self.deferred_waiting.difference_update(stopped_preempted)
        error_req_ids = set(self.grammar_compile_error_reqs)
        self.grammar_compile_error_reqs.clear()
        error_req_ids.update(self.encoder_cache_mismatch_reqs)
        self.encoder_cache_mismatch_reqs.clear()
        if self.ec_connector is not None:
            error_req_ids.update(self.ec_connector.take_unavailable_requests())
        if error_req_ids:
            for request in self.finish_requests(error_req_ids, RequestStatus.FINISHED_ERROR):
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                    )
                )
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)
        if self.ec_connector is not None and ec_connector_output:
            self.ec_connector.update_connector_output(ec_connector_output)
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if self.connector:
            scheduler_kv_connector_stats = self.connector.get_kv_connector_stats()
            if (
                scheduler_kv_connector_stats is not None
                and not scheduler_kv_connector_stats.is_empty()
            ):
                kv_connector_stats = (
                    kv_connector_stats.aggregate(scheduler_kv_connector_stats)
                    if kv_connector_stats is not None
                    else scheduler_kv_connector_stats
                )
        ec_connector_stats: ECConnectorStats | None = (
            ec_connector_output.ec_connector_stats if ec_connector_output else None
        )
        if self.ec_connector:
            scheduler_ec_connector_stats = self.ec_connector.get_ec_connector_stats()
            if (
                scheduler_ec_connector_stats is not None
                and not scheduler_ec_connector_stats.is_empty()
            ):
                ec_connector_stats = (
                    ec_connector_stats.aggregate(scheduler_ec_connector_stats)
                    if ec_connector_stats is not None
                    else scheduler_ec_connector_stats
                )
        events = self.kv_cache_manager.take_events()
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                events.extend(connector_events)
        if events:
            self.kv_event_publisher.publish(KVEventBatch(ts=time.time(), events=events))  # pyright: ignore[reportArgumentType]
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs) for client_index, outs in outputs.items()
        }
        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            for client_index, finished_set in finished_req_ids.items():
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()
        if (
            stats := self.make_stats(
                None,
                kv_connector_stats,
                model_runner_output.cudagraph_stats,
                None,
                ec_connector_stats=ec_connector_stats,
            )
        ) is not None:
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            eco.scheduler_stats = stats
        return engine_core_outputs

    @override
    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        status = request.status
        stopped = False
        for count, token in enumerate(new_token_ids, 1):
            request.append_output_token_ids(token)
            stopped = stop(request, self.max_model_len)
            if stopped:
                del new_token_ids[count:]
                break
        # Placeholders were zeroed at preemption; a stale delivery leaves them.
        if not is_stale:
            request.num_output_placeholders -= len(new_token_ids)
            assert request.num_output_placeholders >= 0
        if status == RequestStatus.RUNNING:
            self.kv_cache_manager.cache_blocks(
                request, request.num_computed_tokens - request.num_output_placeholders
            )
        return new_token_ids, stopped

    @override
    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Each request's computed tokens advance after the step is scheduled, and each request
        # past its prompt takes the placeholders of the tokens the step samples and drafts.
        prefills = self._inflight_prefills
        has_prefills = bool(prefills)
        fenced = self.defer_block_free
        sched_seq = self.sched_step_seq
        drafts = scheduler_output.scheduled_spec_decode_tokens
        has_drafts = bool(drafts)
        sampled = self.num_sampled_tokens_per_step
        use_v2 = getattr(self, "use_v2_model_runner", True)
        next_step = self.current_step + self.decode_stagger if use_v2 else 0
        self._spec_token_placeholders = placeholders = [
            -1
        ] * scheduler_output.num_spec_tokens_to_schedule
        structured = pending = False
        requests_get = self.requests.__getitem__
        len_fn = len
        if not has_prefills and not has_drafts:
            for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
                request = requests_get(req_id)
                computed = request.num_computed_tokens + scheduled
                request.num_computed_tokens = computed
                request.num_in_flight_tokens += scheduled
                if fenced:
                    request.last_sched_seq = sched_seq
                ph = request.num_output_placeholders
                is_chunk = computed < len_fn(request._all_token_ids) + ph  # pyright: ignore[reportPrivateUsage]
                request.is_prefill_chunk = is_chunk
                if is_chunk:
                    continue
                if request.structured_output_request is not None:
                    structured = True
                    if ph > 0:
                        pending = True
                request.num_output_placeholders = ph + sampled
                request.spec_token_ids = placeholders
                if use_v2:
                    request.next_decode_eligible_step = next_step
        else:
            for req_id, scheduled in scheduler_output.num_scheduled_tokens.items():
                request = requests_get(req_id)
                computed = request.num_computed_tokens + scheduled
                request.num_computed_tokens = computed
                request.num_in_flight_tokens += scheduled
                if fenced:
                    request.last_sched_seq = sched_seq
                ph = request.num_output_placeholders
                is_chunk = computed < len_fn(request._all_token_ids) + ph  # pyright: ignore[reportPrivateUsage]
                request.is_prefill_chunk = is_chunk
                if is_chunk:
                    continue
                if request.structured_output_request is not None:
                    structured = True
                    if ph > 0:
                        pending = True
                if has_prefills:
                    prefills.discard(request)
                request.num_output_placeholders = (
                    ph + sampled + (len_fn(drafts.get(req_id, ())) if has_drafts else 0)
                )
                request.spec_token_ids = placeholders
                if use_v2:
                    request.next_decode_eligible_step = next_step
        scheduler_output.has_structured_output_requests |= structured
        scheduler_output.pending_structured_output_tokens |= pending
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()

    @override
    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        iteration_details: IterationDetails | None = None,
    ) -> CachedRequestData:
        if (self.use_pp and not self.scheduler_config.async_scheduling) or (
            iteration_details is not None
        ):
            return super()._make_cached_request_data(
                running_reqs,
                num_scheduled_tokens,
                spec_decode_tokens,
                req_to_new_blocks,
                iteration_details,
            )
        req_ids: list[str] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []
        empty_blocks = self.kv_cache_manager.empty_kv_cache_blocks
        req_ids_add = req_ids.append
        new_blocks_add = new_block_ids.append
        comp_add = num_computed_tokens.append
        out_add = num_output_tokens.append
        blk_get = req_to_new_blocks.__getitem__
        for req in running_reqs:
            req_id = req.request_id
            req_ids_add(req_id)
            blks = blk_get(req_id)
            if blks is empty_blocks:
                new_blocks_add(None)
            else:
                groups = blks.blocks
                has_any = False
                for g in groups:
                    if g:
                        has_any = True
                        break
                if has_any:
                    new_blocks_add(tuple([[b.block_id for b in g] if g else [] for g in groups]))
                else:
                    new_blocks_add(None)
            comp_add(req.num_computed_tokens)
            out_add(len(req._output_token_ids) + req.num_output_placeholders)  # pyright: ignore[reportPrivateUsage]
        return CachedRequestData(
            req_ids=req_ids,
            new_token_ids=[],
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )


class Scheduler(  # pyright: ignore[reportUnsafeMultipleInheritance, reportIncompatibleMethodOverride]
    Budget, VllmScheduler
):
    """vLLM's scheduler, allocating by owner, each chip's prompt rows budgeted."""


class AsyncScheduler(  # pyright: ignore[reportUnsafeMultipleInheritance, reportIncompatibleMethodOverride]
    Budget, NarrowScheduler
):
    """vLLM's asynchronous scheduler, allocating by owner, each chip's prompt rows budgeted,
    plain decode steps narrowed."""
