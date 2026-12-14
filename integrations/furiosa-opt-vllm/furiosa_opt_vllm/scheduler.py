"""The plugin's scheduler: vLLM's, allocating by owner (`spread.Owning`), with each chip's prompt
rows a step admitted against the launches the engine forms (`Budget`).

- A step's rows on their owners form as many launches as its decode rows form alone. The engine's
  launch prefix (`Owning.prefix`) decides each prompt chunk, and a chip that refuses rows takes no
  more that step.
- A chip's share of a step's rows is --max-num-scheduled-tokens / chips. While decode runs, a chip
  takes prompt rows up to its share less its decode rows, at least `floor` and at most `pieces`.
  With `cap = "always"`, the share bounds every step's rows on a chip, decode rows counted.
- A new request waits for the chip that holds its prefix while that chip has no room, at most
  `holder` steps; then another chip restores the prefix from the host tier.
- With `tails`, a tail (a hand-off, or a prompt with at most `TAIL` rows left) leads its waiting
  queue, and a longer prompt takes only the rows its chip's ready tails leave, at least `CREEP` a
  chip. A ready tail counts only while its chip's launch keeps one of its `PIECES` for it, after one
  for each running longer prompt; a hand-off whose record its prefill server has yet to publish
  counts none.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.scheduler import Scheduler as VllmScheduler
from vllm.v1.request import RequestStatus

from furiosa_opt_vllm import narrow
from furiosa_opt_vllm.additional import Borrow, Section
from furiosa_opt_vllm.evidence import Evidence
from furiosa_opt_vllm.spread import DECODER, TILE, Manager, Owning, handed, local_prefill, published

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

# Prompt rows left of a request that goes ahead of longer prompt work, and the rows a chip a longer
# prompt keeps a step behind tails.
TAIL: Final = 64
CREEP: Final = 8
# Fallback prompt pieces a chip's launch holds when no engine capability is published.
DEFAULT_PROMPT_PIECES: Final = 7
# Steps a prompt waits for its chip to fall below the step's busiest decode chip before it takes the
# chip's whole budget.
PATIENCE: Final = 2
# Per-chip remote-KV prefetch depth, per-chip step pacing, prefill admission cap, and decode slack.
PREFETCH_DEPTH: Final = 12
PREFETCH_STEP: Final = 2
PREFETCH_PREFILL: Final = 4
HANDOFF_SLACK: Final = 8
# Bounded FIFO cohort size and low-queue ready-wait age cap for multi-chip prefill depth balance.
DEPTH_COHORT: Final = 64
DEPTH_MAX_AGE: Final = 32


@dataclass(slots=True)
class _PendingAdmission:
    """Counters optimistically incremented for an unowned admission, rolled back if vLLM rejects."""

    request: Request
    owner: int
    counted_kv: bool
    counted_handoff: bool
    counted_long: bool


def prompting(request: Request, computed: int) -> bool:
    return computed < max(request.num_prompt_tokens, request.num_tokens - 1)


def left(request: Request, computed: int) -> int:
    """The request's prompt rows not yet computed."""
    return max(request.num_prompt_tokens, request.num_tokens - 1) - computed


def tail(request: Request) -> bool:
    """Whether the request's prompt work is a tail: a prefill server's hand-off, which resumes at
    its prompt's last block-hash boundary, or at most `TAIL` rows left of a prompt it already
    started."""
    if handed(request):
        return True
    return 0 < request.num_computed_tokens and left(request, request.num_computed_tokens) <= TAIL


class Budget:
    """A step's prompt rows on each chip of a cache that keeps each block on one chip, as the module
    says."""

    borrow: Borrow | None = None
    max_prompt_pieces: int = DEFAULT_PROMPT_PIECES
    _stashed_waiting: Any = None
    _stashed_handoffs: list[Request] | None = None
    _stashed_fills: list[tuple[Request, list[Request]]] | None = None

    @property
    def _scheduler(self) -> VllmScheduler:
        return self  # type: ignore[return-value]

    @property
    def _owning(self) -> Owning:
        return self  # type: ignore[return-value]

    def __init__(self, vllm_config: VllmConfig, *args: Any, **kwargs: Any) -> None:
        super().__init__(vllm_config, *args, **kwargs)  # pyright: ignore[reportCallIssue]
        section = Section.parse(vllm_config)
        scheduled = vllm_config.scheduler_config.max_num_scheduled_tokens
        chips = published(vllm_config)
        self.rows = None if scheduled is None or chips is None else scheduled // chips[0]
        self.pieces = section.pieces
        self.max_prompt_pieces = self._owning.prompt_pieces(DEFAULT_PROMPT_PIECES)
        self.borrow = section.borrow
        self.spare: list[int] = []
        self.borrowers: dict[int, str] = {}
        self.floor = section.floor
        self.always = section.cap == "always"
        self.patience = section.holder
        self.tails = section.tails
        self.evidence = Evidence.open(section.trace, self._scheduler.hash_block_size)
        # The steps each prompting request has waited for its chip.
        self.deferred: dict[str, int] = {}
        # Each unplaced request's chip of its longest device prefix, none past a hitless one.
        self.holders: dict[str, int | None] = {}
        # A step's budgets, chunks and refused chips, empty before the first step.
        self.left: list[int] = []
        self.below: list[int] = []
        self.counted: set[str] = set()
        self.chips: list[int] = []
        self.step: list[tuple[int, int, int]] = []
        self.base = None
        self._base_loaded = False
        self._base_step_len = 0
        self._deferred_pushes: list[tuple[tuple[int, int, int], bool]] = []
        self._pushed_pieces: list[int] = []
        self._pushed_rows: list[int] = []
        self._fast_caps_key: tuple[int, int, int] | None = None
        self._fast_decode_cap = 0
        self._fast_piece_cap = 0
        self._fast_prompt_cap = 0
        self.held = 1
        self.full: set[int] = set()
        self.demand: list[int] = []
        self.crept: list[int] = []
        self._prefetch_cold: set[str] = set()
        self._cold_times: deque[float] = deque()
        self._buffered: list[int] = []
        self._buffered_fill: list[int] = []
        self._admitted_kv: list[int] = []
        self._long: list[int] = []
        self._retries: list[int] = [0, 0]
        self._buffered_total = 0
        self._buffered_handoff = 0
        self._admitted_total = 0
        self._admitted_handoff = 0
        self._prefetch_limit = 0
        self._spec_blocks = 0
        self._watermark = 0
        self._last_admitted: _PendingAdmission | None = None
        self._reserved_r1: str | None = None
        self._stashed_waiting: Any = None
        self._stashed_handoffs: list[Request] = []
        self._stashed_fills: list[tuple[Request, list[Request]]] = []
        self._cohort_ids: set[str] = set()
        self._cohort_asc = True
        self._cohort_last = 0
        self._step_num = 0
        self._kv_ready_since: dict[str, int] = {}
        self._init_tally()

    def _init_tally(self) -> None:
        self._tally_dirty = True
        self._tally_chips = 0
        self._tally_gen = 0
        self._tally_running_ref: list[Request] | None = None
        self._tally_decode: list[int] = []
        self._tally_steady: dict[str, tuple[Request, int]] = {}
        self._tally_nonsteady: dict[str, Request] = {}
        self._tally_expiring: dict[int, list[str]] = {}
        self._tally_step_key: tuple[int, ...] | None = None
        self._tally_step_base: list[tuple[int, int, int]] = []

    @staticmethod
    def _classify_running(request: Request, owner: int | None) -> int:
        computed = request.num_computed_tokens
        if computed < request.num_prompt_tokens or computed < len(request._all_token_ids) - 1:  # pyright: ignore[reportPrivateUsage]
            return 1
        if (
            request.num_output_placeholders > 0
            and request.max_tokens is not None
            and computed + 2 - request.num_output_placeholders
            >= request.num_prompt_tokens + request.max_tokens
        ):
            return 0
        return 2 if owner is not None else 0

    def _schedule_expiry(self, request: Request, gen: int) -> None:
        if request.max_tokens is None:
            return
        margin = (request.num_prompt_tokens + request.max_tokens) - (
            request.num_computed_tokens + 1
        )
        self._tally_expiring.setdefault(gen + max(1, margin), []).append(request.request_id)

    def _drop_tally(self, req_id: str) -> None:
        if "_tally_dirty" not in self.__dict__:
            return
        entry = self._tally_steady.pop(req_id, None)
        if entry is not None:
            self._tally_decode[entry[1]] -= 1
            return
        self._tally_nonsteady.pop(req_id, None)

    def _decode_tally(
        self, chips: int, scheduler: VllmScheduler, manager: Manager
    ) -> tuple[list[int], list[int], list[Request]]:
        if "_tally_dirty" not in self.__dict__:
            self._init_tally()
        running = scheduler.running
        owners_get = manager.owners.get
        classify = self._classify_running
        if (
            not self._tally_dirty
            and self._tally_chips == chips
            and self._tally_running_ref is running
            and len(self._tally_steady) + len(self._tally_nonsteady) == len(running)
            and getattr(scheduler, "speculative_config", None) is None
        ):
            self._tally_gen += 1
            gen = self._tally_gen
            steady = self._tally_steady
            nonsteady = self._tally_nonsteady
            tally_decode = self._tally_decode
            for req_id in self._tally_expiring.pop(gen, ()):
                entry = steady.get(req_id)
                if entry is None:
                    continue
                req, prev_owner = entry
                owner = owners_get(req_id)
                cls = classify(req, owner)
                if cls == 2 and owner == prev_owner:
                    self._schedule_expiry(req, gen)
                else:
                    del steady[req_id]
                    tally_decode[prev_owner] -= 1
                    if cls == 2 and owner is not None:
                        steady[req_id] = (req, owner)
                        tally_decode[owner] += 1
                        self._schedule_expiry(req, gen)
                    else:
                        nonsteady[req_id] = req
            long_counts = [0] * chips
            prompts: list[Request] = []
            promoted: list[str] = []
            for req_id, req in nonsteady.items():
                owner = owners_get(req_id)
                cls = classify(req, owner)
                if cls == 1:
                    prompts.append(req)
                    if owner is not None and not handed(req):
                        long_counts[owner] += 1
                elif cls == 2 and owner is not None:
                    steady[req_id] = (req, owner)
                    tally_decode[owner] += 1
                    promoted.append(req_id)
                    self._schedule_expiry(req, gen)
            for req_id in promoted:
                del nonsteady[req_id]
            return tally_decode.copy(), long_counts, prompts

        self._tally_gen += 1
        gen = self._tally_gen
        decode = [0] * chips
        long_counts = [0] * chips
        prompts = []
        steady = {}
        nonsteady = {}
        self._tally_expiring.clear()
        for req in running:
            req_id = req.request_id
            owner = owners_get(req_id)
            cls = classify(req, owner)
            if cls == 1:
                prompts.append(req)
                nonsteady[req_id] = req
                if owner is not None and not handed(req):
                    long_counts[owner] += 1
            elif cls == 2 and owner is not None:
                decode[owner] += 1
                steady[req_id] = (req, owner)
                self._schedule_expiry(req, gen)
            else:
                nonsteady[req_id] = req
        self._tally_chips = chips
        self._tally_running_ref = running
        self._tally_decode = decode
        self._tally_steady = steady
        self._tally_nonsteady = nonsteady
        self._tally_dirty = False
        return decode.copy(), long_counts, prompts

    def budgets(self, decode: list[int]) -> list[int]:
        """Each chip's prompt rows this step beside its `decode` rows, none while no chip
        decodes."""
        if self.rows is None or not any(decode):
            return []
        budgets = [max(self.floor, self.rows - rows) for rows in decode]
        return budgets if self.pieces is None else [min(budget, self.pieces) for budget in budgets]

    def schedule(self, *args: Any, **kwargs: Any) -> SchedulerOutput:
        scheduler = self._scheduler
        manager = scheduler.kv_cache_manager
        if not isinstance(manager, Manager):
            return super().schedule(*args, **kwargs)  # pyright: ignore[reportAttributeAccessIssue]
        chips = len(manager.block_pool.free_block_queue.queues)
        owners = manager.owners
        owners_get = owners.get
        decode, self._long, prompts = self._decode_tally(chips, scheduler, manager)
        self.left = self.budgets(decode)
        if self.borrow is not None:
            self.borrowers.clear()
            self.spare = []
            if self.rows is not None and max(decode, default=0) <= self.borrow.decode:
                self.spare = [
                    max(0, min(self.borrow.rows, self.rows - width) - normal)
                    for width, normal in zip(decode, self.left, strict=True)
                ]
        manager.budgets = list(self.left)
        # Each chip's prompt rows up to the next tile ceiling (at least half a tile above the
        # busiest decode chip, bounded by `self.rows`) so balanced chips still admit fill work.
        busiest = max(decode, default=0)
        ceil = max(((busiest + TILE - 1) // TILE) * TILE, busiest + TILE // 2)
        if self.rows is not None:
            ceil = min(self.rows, ceil)
        self.below = [max(0, ceil - rows) for rows in decode] if self.left else []
        self.counted.clear()
        reqs = scheduler.requests
        if self.deferred:
            self.deferred = {name: steps for name, steps in self.deferred.items() if name in reqs}
        self.chips = list(decode)
        decode_key = tuple(decode)
        if decode_key != self._tally_step_key:
            self._tally_step_key = decode_key
            self._tally_step_base = [
                tok for c, r in enumerate(decode) if r for tok in ((c, 0, 1),) * r
            ]
        self.step = self._tally_step_base.copy()
        self._reserved_r1 = None
        if not self.left and self.deferred:
            for req in scheduler.kv_holding_waiting:
                if (
                    req.status is RequestStatus.WAITING
                    and self.deferred.get(req.request_id, 0) > 0
                    and req.num_computed_tokens > 0
                    and req.num_tokens - req.num_computed_tokens == 1
                    and (ow := owners_get(req.request_id)) is not None
                ):
                    self.chips[ow] += 1
                    self.step.append((ow, req.num_computed_tokens, 1))
                    self._reserved_r1 = req.request_id
                    break
        self.base = None
        self._base_loaded = False
        self._base_step_len = len(self.step)
        self._deferred_pushes = []
        self._pushed_pieces = [0] * chips
        self._pushed_rows = [0] * chips
        self._probe_fast_caps(chips)
        self.full = {
            c for c, b in enumerate(self.left) if b <= 0 and (not self.spare or self.spare[c] <= 0)
        }
        if (
            self.prefix is not None
            and self._fast_decode_cap > 0
            and max(self.chips, default=0) <= self._fast_decode_cap
        ):
            self.held = 1
        else:
            self._ensure_base()
            self.held = max(1, self.formed())
        manager.closed = self.full
        if self.holders:
            self.holders = {n: c for n, c in self.holders.items() if n in reqs and n not in owners}
        self._settle_admitted(manager)
        self.demand, self.crept = [0] * chips, [0] * chips
        if self.left and self.tails:
            self.lead(chips, prompts, decode)
        self._buffered = [0] * chips
        self._buffered_fill = [0] * chips
        self._admitted_kv = [0] * chips
        self._retries = [0, 0]
        self._buffered_total = self._buffered_handoff = self._admitted_total = (
            self._admitted_handoff
        ) = 0
        self._prefetch_limit = (
            min(PREFETCH_DEPTH, max(1, scheduler.max_num_running_reqs))
            if scheduler.connector
            else 0
        )
        spec_blocks = scheduler._spec_decode_step_blocks  # pyright: ignore[reportPrivateUsage]
        self._spec_blocks = spec_blocks() if callable(spec_blocks) else spec_blocks
        self._watermark = manager.watermark_blocks if scheduler.running else 0
        for req in scheduler.kv_holding_waiting:
            if (owner := owners_get(req.request_id)) is not None:
                self._buffered[owner] += 1
                self._buffered_total += 1
                if handed(req):
                    self._buffered_handoff += 1
                else:
                    self._buffered_fill[owner] += 1
        self._prefetch_cold &= reqs.keys()
        self._cold_times = deque(
            r.arrival_time
            for r in (scheduler.waiting if self._prefetch_cold else ())
            if r.request_id in self._prefetch_cold and not (self.tails and tail(r))
        )
        self._stashed_waiting = None
        self._stashed_handoffs = []
        self._stashed_fills: list[tuple[Request, list[Request]]] = []
        if self._prefill_balance(chips, manager):
            self._balance_prefill(scheduler)
        try:
            output = super().schedule(*args, **kwargs)  # pyright: ignore[reportAttributeAccessIssue]
        finally:
            self._restore_waiting(scheduler)
        if output is None or not hasattr(output, "scheduled_new_reqs"):
            self._tally_dirty = True
        else:
            reqs_map = scheduler.requests
            steady = self._tally_steady
            nonsteady = self._tally_nonsteady
            for new_req in output.scheduled_new_reqs:
                rid = new_req.req_id
                if rid not in steady and rid not in nonsteady:
                    req_obj = reqs_map.get(rid)
                    if req_obj is not None:
                        nonsteady[rid] = req_obj
            if len(steady) + len(nonsteady) != len(scheduler.running):
                self._tally_dirty = True
            else:
                self._tally_running_ref = scheduler.running
        if self.evidence is not None:
            self.evidence.scheduled(scheduler, output)
        return output

    def add_request(self, request: Request) -> None:
        super().add_request(request)  # pyright: ignore[reportAttributeAccessIssue]
        scheduler = self._scheduler
        if self.evidence is not None and isinstance(scheduler.kv_cache_manager, Manager):
            self.evidence.arrived(scheduler, request)

    def update_from_output(
        self, scheduler_output: SchedulerOutput, *args: Any, **kwargs: Any
    ) -> Any:
        outputs = super().update_from_output(scheduler_output, *args, **kwargs)  # pyright: ignore[reportAttributeAccessIssue]
        if "_tally_dirty" in self.__dict__ and not self._tally_dirty:
            running = self._scheduler.running
            if len(self._tally_steady) + len(self._tally_nonsteady) != len(running):
                self._tally_dirty = True
            else:
                self._tally_running_ref = running
        if self.evidence is not None:
            self.evidence.updated(cast("VllmScheduler", cast("object", self)), scheduler_output)
        return outputs

    def _free_request(self, request: Request, *args: Any, **kwargs: Any) -> Any:
        self._drop_tally(request.request_id)
        scheduler = cast("VllmScheduler", cast("object", self))
        if self.evidence is not None and isinstance(scheduler.kv_cache_manager, Manager):
            self.evidence.freed(scheduler, request)
        return super()._free_request(request, *args, **kwargs)  # pyright: ignore[reportAttributeAccessIssue]

    def shutdown(self) -> None:
        super().shutdown()  # pyright: ignore[reportAttributeAccessIssue]
        if self.evidence is not None:
            self.evidence.close()

    def lead(self, chips: int, prompts: list[Request], decode: list[int]) -> None:
        scheduler = self._scheduler
        manager = cast("Manager", scheduler.kv_cache_manager)
        owners_get, waiting_remote = manager.owners.get, RequestStatus.WAITING_FOR_REMOTE_KVS
        finished = scheduler.finished_recving_kv_req_ids
        kvhw = scheduler.kv_holding_waiting
        for queue in (kvhw, scheduler.waiting):
            tails = [r for r in queue if tail(r) and not self.borrowed(r)]
            if not tails:
                continue
            if queue is kvhw:
                tails.sort(
                    key=lambda r: (
                        decode[ow]
                        if (r.status is not waiting_remote or r.request_id in finished)
                        and (ow := owners_get(r.request_id)) is not None
                        else 1 << 30
                    )
                )
            if any(a is not b for a, b in zip(tails, queue, strict=False)):
                queue.remove_requests(tails)
                queue.prepend_requests(reversed(tails))
        owning = self._owning
        pieces = [self.max_prompt_pieces] * chips
        for req in prompts:
            if not tail(req) and (ow := owners_get(req.request_id)) is not None:
                pieces[ow] -= 1
        total_pieces = sum(p for p in pieces if p > 0)
        quantum = scheduler.hash_block_size
        queues = (
            (prompts, kvhw)
            if scheduler.connector is not None
            else (prompts, kvhw, scheduler.waiting)
        )
        for queue in queues:
            for req in queue:
                if total_pieces <= 0:
                    return
                if (
                    (req.status is waiting_remote and req.request_id not in finished)
                    or (req.num_computed_tokens == 0 and scheduler.connector is not None)
                    or not prompting(req, req.num_computed_tokens)
                    or self.borrowed(req)
                    or not tail(req)
                    or owning.asleep(req)
                ):
                    continue
                ow = owners_get(req.request_id)
                chip = ow if ow is not None else max(range(chips), key=pieces.__getitem__)
                if pieces[chip] <= 0:
                    continue
                pieces[chip] -= 1
                total_pieces -= 1
                self.demand[chip] += (
                    left(req, req.num_computed_tokens)
                    if req.num_computed_tokens
                    else req.num_prompt_tokens - (req.num_prompt_tokens - 1) // quantum * quantum
                )

    def _probe_fast_caps(self, chips: int) -> None:
        """Probe the launch prefix once for a conservative single-launch envelope so steady steps
        avoid rebuilding the full decode prefix when every admitted chunk stays inside it."""
        key = (id(self.prefix), chips, self.rows or 0, self.max_prompt_pieces)
        if key == getattr(self, "_fast_caps_key", None):
            return
        self._fast_caps_key = key
        self._fast_decode_cap = self._fast_piece_cap = self._fast_prompt_cap = 0
        if self.prefix is None or self.rows is None or self.rows <= 0 or chips <= 0:
            return
        cap = self.rows
        prefix = self.prefix

        def fits_envelope(p_cap: int, r_cap: int) -> bool:
            if p_cap <= 0 or r_cap < 2 * p_cap:
                return False
            dec_each = cap - r_cap
            base_dec = [(c, 0, 1) for c in range(chips) for _ in range(dec_each)]
            probe = prefix(base_dec)
            big = r_cap - 2 * (p_cap - 1)
            for c in range(chips):
                for _ in range(p_cap - 1):
                    probe.push((c, 63, 2), False)
                if c + 1 < chips:
                    probe.push((c, 63, big), False)
            if len(probe.ends((chips - 1, 63, big), False)) != 1:
                return False
            if p_cap > 1:
                single = prefix(base_dec)
                for c in range(chips - 1):
                    single.push((c, 63, r_cap), False)
                if len(single.ends((chips - 1, 63, r_cap), False)) != 1:
                    return False
            return True

        try:
            decode_all = [(c, 0, 1) for c in range(chips) for _ in range(cap)]
            if len(prefix(decode_all).ends(None, False)) != 1:
                return
            self._fast_decode_cap = cap
            upper = min(cap, 256)
            for limit in (16, 8):
                piece_cap = min(self.max_prompt_pieces, limit, upper // 2)
                if piece_cap <= 0:
                    continue
                if fits_envelope(piece_cap, upper):
                    self._fast_piece_cap = piece_cap
                    self._fast_prompt_cap = upper
                    return
                if fits_envelope(piece_cap, 2 * piece_cap):
                    low, high = 2 * piece_cap, upper - 1
                    while low < high:
                        mid = (low + high + 1) // 2
                        if fits_envelope(piece_cap, mid):
                            low = mid
                        else:
                            high = mid - 1
                    self._fast_piece_cap = piece_cap
                    self._fast_prompt_cap = low
                    return
        except (OSError, ValueError, NotImplementedError, AttributeError):
            self._fast_decode_cap = self._fast_piece_cap = self._fast_prompt_cap = 0

    def _ensure_base(self) -> None:
        if self._base_loaded or self.base is not None or self.prefix is None:
            return
        base = self.prefix(self.step[: self._base_step_len])
        for chunk, parted in self._deferred_pushes:
            base.push(chunk, parted)
        self.base = base
        self._base_loaded = True

    def formed(self, chunk: tuple[int, int, int] | None = None, *, parted: bool = False) -> int:
        """The launches the engine forms of the step's chunks and `chunk` after them, parting over
        the chips when `parted`, more than a step holds when it refuses them."""
        count = len(self.step) + (chunk is not None)
        if self.prefix is None or not count:
            return 1
        if (
            chunk is not None
            and not parted
            and not self._base_loaded
            and self.base is None
            and self.held == 1
            and self._fast_decode_cap > 0
        ):
            owner, _computed, rows = chunk
            if (
                owner < len(self._pushed_pieces)
                and self.chips[owner] + rows <= self._fast_decode_cap
                and self._pushed_pieces[owner] + 1 <= self._fast_piece_cap
                and self._pushed_rows[owner] + rows <= self._fast_prompt_cap
            ):
                return 1
        self._ensure_base()
        if self.base is None:
            return 1
        try:
            return len(self.base.ends(chunk, parted))
        # A step root that holds no launch of the chunks refuses them as unsupported.
        except (OSError, ValueError, NotImplementedError):
            return count + 1

    def fit(self, owner: int, computed: int, tokens: int, *, parted: bool = False) -> int:
        """The most of `tokens` rows after `computed` positions that `owner` runs, or that part
        over the chips when `parted`, beside the step's rows in the launches its decode rows form,
        admitted to the step."""

        def holds(rows: int) -> bool:
            return self.formed((owner, computed, rows), parted=parted) <= self.held

        if tokens <= 0 or not parted and owner in self.full:
            return 0
        if parted:
            tokens = tokens if holds(tokens) else self.most(holds, tokens)
            if tokens:
                self.step.append((owner, computed, tokens))
                if self.base is not None:
                    self.base.push((owner, computed, tokens), parted)
                elif self.prefix is not None:
                    self._deferred_pushes.append(((owner, computed, tokens), parted))
            return tokens
        if self.always and self.rows is not None:
            tokens = min(tokens, max(0, self.rows - self.chips[owner]))
            if tokens <= 0:
                self.full.add(owner)
                return 0
        if not holds(tokens):
            if tokens > 1 or self.left:
                self.full.add(owner)
            tokens = self.most(holds, tokens)
        if tokens:
            self.step.append((owner, computed, tokens))
            self.chips[owner] += tokens
            if owner < len(self._pushed_pieces):
                self._pushed_pieces[owner] += 1
                self._pushed_rows[owner] += tokens
            if self.always and self.rows is not None and self.chips[owner] >= self.rows:
                self.full.add(owner)
            if self.base is not None:
                self.base.push((owner, computed, tokens))
            elif self.prefix is not None:
                self._deferred_pushes.append(((owner, computed, tokens), False))
        return tokens

    @staticmethod
    def most(holds: Callable[[int], bool], tokens: int) -> int:
        """The most rows below `tokens` that `holds`."""
        low, high = 0, tokens - 1
        while low < high:
            middle = (low + high + 1) // 2
            if holds(middle):
                low = middle
            else:
                high = middle - 1
        return low

    def holder(self, request: Request) -> int | None:
        """The chip of `request`'s longest device prefix, None for a request no chip holds a prefix
        of."""
        if request.request_id not in self.holders:
            manager = cast("Manager", cast("VllmScheduler", cast("object", self)).kv_cache_manager)
            hits = manager.hits(request)
            best = max(range(len(hits)), key=hits.__getitem__)
            self.holders[request.request_id] = best if hits[best] > 0 else None
        return self.holders[request.request_id]

    def borrowed(self, request: Request) -> bool:
        return (
            self.borrow is not None
            and bool(self.spare)
            and (DECODER in (request.kv_transfer_params or {}) or local_prefill(request))
        )

    def allowed(self, owner: int, request: Request) -> int:
        """Prompt rows `request` takes on `owner` this step: with tails, its chip's room below the
        step's tile ceiling until it waited `PATIENCE` steps; else the chip's whole budget.
        """
        if self.borrowed(request):
            if self.borrowers.get(owner, request.request_id) != request.request_id:
                return 0
            return max(0, self.left[owner] + self.spare[owner] - self.demand[owner])
        if (
            not self.tails
            or handed(request)
            or self.deferred.get(request.request_id, 0) >= PATIENCE
        ):
            return self.left[owner]
        return min(self.left[owner], self.below[owner])

    def defer(self, request: Request) -> None:
        """Counts a step `request` waits for its chip, once a step."""
        if request.request_id not in self.counted:
            self.counted.add(request.request_id)
            self.deferred[request.request_id] = self.deferred.get(request.request_id, 0) + 1

    def _handoff_load(self, request: Request) -> bool:
        return (
            bool(self.left)
            and request.num_computed_tokens == 0
            and handed(request)
            and self._scheduler.connector is not None
        )

    def room(self, owner: int, request: Request) -> bool:
        """Whether `owner` takes rows of `request` this step, counting a step it waits once."""
        if request.request_id == self._reserved_r1:
            return True
        if self._handoff_load(request):
            manager = cast("Manager", self._scheduler.kv_cache_manager)
            return (
                not self._prefetch_limit or self._buffered_handoff < HANDOFF_SLACK * len(self.chips)
            ) and (
                self.rows is None or self._decode_rows(manager)[owner] < self.rows + HANDOFF_SLACK
            )
        if owner in self.full:
            return False
        if self.always and self.rows is not None and self.chips[owner] >= self.rows:
            return False
        if self.left and self.allowed(owner, request) <= 0:
            self.defer(request)
            return False
        if (
            not self.left
            and request.num_computed_tokens > 0
            and request.num_tokens - request.num_computed_tokens == 1
            and self.formed((owner, request.num_computed_tokens, 1)) > self.held
        ):
            self.defer(request)
            return False
        return True

    def _decode_rows(self, manager: Manager) -> list[int]:
        if manager.rows is None or manager.stale:
            _ = manager.tally()
        return cast("list[int]", manager.rows)

    def _closed_for(
        self, manager: Manager, request: Request, is_cold: bool, track_long: bool
    ) -> tuple[set[int], bool]:
        chips, decode_mode = len(self.chips), bool(self.left)
        if self._handoff_load(request):
            if (
                self._prefetch_limit
                and not is_cold
                and self._buffered_handoff >= HANDOFF_SLACK * chips
            ):
                return set(range(chips)), False
            lim = self.rows + HANDOFF_SLACK if self.rows is not None else 0
            closed = {c for c, r in enumerate(self._decode_rows(manager)) if lim and r >= lim}
            return closed, False
        closed = set(self.full)
        if self.always and self.rows is not None:
            closed.update(c for c, rows in enumerate(self.chips) if rows >= self.rows)
        if self._prefetch_limit and not is_cold:
            buf = self._buffered_fill if decode_mode and self._buffered_fill else self._buffered
            closed.update(
                c
                for c in range(chips)
                if buf[c] >= self._prefetch_limit
                or (not decode_mode and self._admitted_kv[c] >= PREFETCH_PREFILL)
            )
        if track_long:
            closed.update(c for c in range(chips) if self._long[c] >= self.max_prompt_pieces - 2)
        if decode_mode and (handed(request) or (track_long and len(closed) < chips)):
            dec = self._decode_rows(manager)
            limit = (
                min(dec if handed(request) else (dec[c] for c in range(chips) if c not in closed))
                + 1
            )
            closed.update(c for c in range(chips) if dec[c] > limit)
        blocked = (
            {c for c in range(chips) if c not in closed and self.allowed(c, request) <= 0}
            if decode_mode and not self.borrowed(request)
            else set()
        )
        return closed | blocked, bool(blocked)

    def _settle_admitted(self, manager: Manager) -> None:
        if self._last_admitted is None:
            return
        pending = self._last_admitted
        self._last_admitted = None
        prev = pending.request
        if (
            prev.status is RequestStatus.WAITING
            and prev.num_computed_tokens == 0
            and not self._scheduler._holds_kv_blocks(prev)  # pyright: ignore[reportPrivateUsage]
        ):
            if prev.request_id in manager.owners:
                manager.forget(prev.request_id, keep_cache=True)
            self._buffered[pending.owner] -= pending.counted_kv
            if self._buffered_fill:
                self._buffered_fill[pending.owner] -= (
                    pending.counted_kv and not pending.counted_handoff
                )
            self._buffered_total -= pending.counted_kv
            self._buffered_handoff -= pending.counted_handoff
            self._admitted_kv[pending.owner] -= pending.counted_kv
            self._admitted_handoff -= pending.counted_handoff
            self._admitted_total -= pending.counted_kv and not pending.counted_handoff
            self._long[pending.owner] -= pending.counted_long and not pending.counted_kv
            self._retries[pending.counted_long] += 1

    def _stash_waiting(self, scheduler: VllmScheduler, request: Request) -> None:
        if (
            self._stashed_waiting is None
            and not scheduler.kv_holding_waiting
            and len(scheduler.waiting) > 1
        ):
            popped = scheduler.waiting.pop_request()
            assert popped is request
            self._stashed_waiting = scheduler.waiting
            tail_only = type(self._stashed_waiting)()
            tail_only.add_request(request)
            scheduler.waiting = tail_only

    def _skip_blocked_handoffs(self, scheduler: VllmScheduler, request: Request) -> None:
        if (
            self._stashed_waiting is None
            and not scheduler.kv_holding_waiting
            and len(scheduler.waiting) > 1
        ):
            popped = scheduler.waiting.pop_request()
            assert popped is request
            if self._stashed_handoffs is None:
                self._stashed_handoffs = []
            skipped = self._stashed_handoffs
            while scheduler.waiting and self._handoff_load(scheduler.waiting.peek_request()):
                skipped.append(scheduler.waiting.pop_request())
            scheduler.waiting.prepend_request(request)

    def _skip_blocked_fills(
        self, scheduler: VllmScheduler, manager: Manager, request: Request
    ) -> None:
        if (
            self._stashed_waiting is not None
            or scheduler.kv_holding_waiting
            or len(scheduler.waiting) <= 1
        ):
            return
        owners = manager.owners
        parts = manager.parts
        leases = manager.leases
        has_eligible = False
        first = True
        for r in scheduler.waiting:
            if first:
                first = False
                continue
            if (
                self._handoff_load(r)
                or r.num_computed_tokens > 0
                or r.request_id in owners
                or (r.num_computed_tokens == 0 and parts)
                or r.request_id in leases
            ):
                has_eligible = True
                break
        if not has_eligible:
            self._stash_waiting(scheduler, request)
            return
        popped = scheduler.waiting.pop_request()
        assert popped is request
        skipped: list[Request] = []
        while scheduler.waiting:
            nxt = scheduler.waiting.peek_request()
            if (
                self._handoff_load(nxt)
                or nxt.num_computed_tokens > 0
                or nxt.request_id in owners
                or (nxt.num_computed_tokens == 0 and parts)
                or nxt.request_id in leases
            ):
                break
            skipped.append(scheduler.waiting.pop_request())
        if skipped:
            if self._stashed_fills is None:
                self._stashed_fills = []
            self._stashed_fills.append((request, skipped))
        scheduler.waiting.prepend_request(request)

    @staticmethod
    def _merge_stashed_fills(
        head: list[Request], fills: list[tuple[Request, list[Request]]]
    ) -> list[Request]:
        by_anchor = {id(anchor): skipped for anchor, skipped in fills}
        merged: list[Request] = []
        for req in head:
            merged.append(req)
            if (skipped := by_anchor.pop(id(req), None)) is not None:
                merged.extend(skipped)
        for skipped in by_anchor.values():
            merged.extend(skipped)
        fills.clear()
        return merged

    def _restore_waiting(self, scheduler: VllmScheduler) -> None:
        stashed = self._stashed_waiting
        handoffs = self._stashed_handoffs
        fills = getattr(self, "_stashed_fills", None)
        if stashed is None and not handoffs and not fills:
            return
        self._stashed_waiting = None
        if stashed is not None:
            head = list(scheduler.waiting)
            scheduler.waiting = stashed
            if fills:
                head = self._merge_stashed_fills(head, fills)
            if handoffs:
                split = next(
                    (i for i, r in enumerate(head) if not self._handoff_load(r)), len(head)
                )
                prefix = head[:split] + handoffs + head[split:]
                handoffs.clear()
            else:
                prefix = head
            if prefix:
                scheduler.waiting.prepend_requests(reversed(prefix))
        else:
            if fills:
                merged = self._merge_stashed_fills(list(scheduler.waiting), fills)
                restored = type(scheduler.waiting)()
                restored.prepend_requests(reversed(merged))
                scheduler.waiting = restored
            if handoffs:
                head = []
                while scheduler.waiting and self._handoff_load(scheduler.waiting.peek_request()):
                    head.append(scheduler.waiting.pop_request())
                scheduler.waiting.prepend_requests(reversed(head + handoffs))
                handoffs.clear()

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        scheduler = self._scheduler
        manager = scheduler.kv_cache_manager
        if isinstance(manager, Manager):
            self._settle_admitted(manager)
        if not isinstance(manager, Manager) or not prompting(request, request.num_computed_tokens):
            return super()._handle_blocked_waiting_request(request)  # pyright: ignore[reportAttributeAccessIssue]
        req_id, decode_mode, chips = request.request_id, bool(self.left), len(self.chips)
        was_unowned, is_cold = req_id not in manager.owners, req_id in self._prefetch_cold
        was_remote = request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
        step_budget = chips if decode_mode else PREFETCH_PREFILL * chips
        owning = self._owning
        if (
            self._cold_times
            and not was_unowned
            and req_id != self._reserved_r1
            and not (self.tails and tail(request))
            and request.arrival_time > self._cold_times[0]
            and (
                decode_mode
                or chips - len(self.full) <= len(self._cold_times)
                or len(scheduler.running) + len(self._cold_times) >= scheduler.max_num_running_reqs
            )
        ):
            return False
        shared = (request.num_computed_tokens == 0 and manager.parts) or req_id in manager.leases
        track_long = bool(decode_mode and self.tails and not handed(request))
        handoff_load = self._handoff_load(request)
        closed, barred = set(self.full), None
        if not shared and was_unowned and request.num_computed_tokens == 0:
            if decode_mode and self._prefetch_limit and not is_cold:
                handoff_done = (
                    self._buffered_handoff >= HANDOFF_SLACK * chips
                    or self._admitted_handoff >= PREFETCH_STEP * chips
                    or self._retries[0] >= PREFETCH_STEP * chips
                )
                fill_done = (
                    self._admitted_total >= step_budget
                    or self._retries[1] >= step_budget
                    or len(self.full) == chips
                )
                if handoff_done and fill_done and not self._prefetch_cold:
                    self._stash_waiting(scheduler, request)
                    return False
                if handoff_load:
                    if handoff_done:
                        if not self._prefetch_cold:
                            self._skip_blocked_handoffs(scheduler, request)
                        return False
                elif fill_done:
                    if not self._prefetch_cold:
                        self._skip_blocked_fills(scheduler, manager, request)
                    return False
            if request.status is RequestStatus.WAITING and owning.asleep(request):
                return False
            closed, budget_blocked = self._closed_for(manager, request, is_cold, track_long)
            if len(closed) == chips:
                if budget_blocked:
                    self.defer(request)
                return False
            if manager.refused_all(
                request, closed, spec_blocks=self._spec_blocks, watermark=self._watermark
            ):
                self._retries[track_long] += 1
                return False
            if (
                not handoff_load
                and (holder := self.holder(request)) is not None
                and holder in closed
            ):
                if self.patience is None or self.deferred.get(req_id, 0) < self.patience:
                    self.defer(request)
                    self._retries[track_long] += 1
                    return False
                barred = holder

        def reject() -> bool:
            if was_unowned:
                self._retries[track_long] += 1
                if req_id in manager.owners:
                    manager.forget(req_id, keep_cache=True)
            return False

        manager.closed, manager.barred = closed, barred
        try:
            if not super()._handle_blocked_waiting_request(request):  # pyright: ignore[reportAttributeAccessIssue]
                return reject()
            if shared:
                return (not self.left or any(self.left)) and not owning.asleep(request)
            owner = manager.owners.get(req_id)
            if owner is None:
                owner = manager.owner(request)
                if not owning.fits(request):
                    return reject()
        finally:
            manager.barred, manager.closed = None, self.full
        if (
            (request.num_computed_tokens == 0 and owner in closed)
            or not self.room(owner, request)
            or owning.asleep(request)
        ):
            return reject()
        if request.num_computed_tokens == 0:
            c_kv = bool(self._prefetch_limit and not is_cold)
            c_ho = c_kv and handoff_load
            self._buffered[owner] += c_kv
            if self._buffered_fill:
                self._buffered_fill[owner] += c_kv and not c_ho
            self._buffered_total += c_kv
            self._buffered_handoff += c_ho
            self._admitted_kv[owner] += c_kv
            self._admitted_handoff += c_ho
            self._admitted_total += c_kv and not handoff_load
            self._long[owner] += track_long and not c_kv
            if was_unowned:
                self._last_admitted = _PendingAdmission(request, owner, c_kv, c_ho, track_long)
        elif was_remote and self._buffered[owner] > 0:
            self._buffered[owner] -= 1
            if handed(request):
                if self._buffered_handoff > 0:
                    self._buffered_handoff -= 1
            elif self._buffered_fill and self._buffered_fill[owner] > 0:
                self._buffered_fill[owner] -= 1
            self._buffered_total -= 1
            self._long[owner] += track_long
        if is_cold:
            self._prefetch_cold.discard(req_id)
            if self._cold_times:
                self._cold_times.popleft()
        return True

    def _reserve_prefill_lookahead(self, request: Request, computed: int, tokens: int) -> int:
        if (
            computed >= request.num_prompt_tokens
            and computed >= len(request._all_token_ids) - 1  # pyright: ignore[reportPrivateUsage]
            and not getattr(self, "num_prefill_lookahead", 0)
        ):
            return tokens
        reserve = super()._reserve_prefill_lookahead  # pyright: ignore[reportAttributeAccessIssue]
        manager = cast("VllmScheduler", cast("object", self)).kv_cache_manager
        if not isinstance(manager, Manager) or not prompting(request, computed):
            return reserve(request, computed, tokens)
        owner = manager.owners.get(request.request_id)
        # A prompt's rows part over the chips only where the manager leases it mirrors.
        shared = (computed == 0 and manager.parts) or request.request_id in manager.leases
        borrowed = not shared and owner is not None and self.borrowed(request)
        if self.borrow is not None and self.pieces is not None and not borrowed:
            tokens = min(tokens, self.pieces)
        if not shared and owner is None:
            return reserve(request, computed, tokens)
        if request.request_id == self._reserved_r1:
            self._reserved_r1 = None
            self.deferred.pop(request.request_id, None)
            return reserve(request, computed, tokens)
        short = self.tails and (tail(request) or left(request, computed) <= TAIL)
        throttled = False
        if self.left:
            budget = sum(self.left) if shared else self.allowed(owner, request)
            throttled = (
                not shared
                and self.tails
                and not short
                and not borrowed
                and budget < self.left[owner]
            )
            tokens = min(tokens, budget)
            if self.tails and not short and shared:
                tokens = min(tokens, max(CREEP * len(self.left), sum(self.left) - sum(self.demand)))
            elif self.tails and not short and not borrowed:
                tokens = min(
                    tokens,
                    max(max(0, CREEP - self.crept[owner]), self.left[owner] - self.demand[owner]),
                )
        tokens = self.fit(
            0 if owner is None else owner,
            computed,
            reserve(request, computed, tokens),
            parted=shared,
        )
        if not shared:
            if self.left and (not tokens or throttled):
                self.defer(request)
            elif tokens and not (self.left and self.tails and not short):
                self.deferred.pop(request.request_id, None)
        if not self.left:
            return tokens
        if not shared:
            extra = min(tokens, self.spare[owner]) if borrowed else 0
            if borrowed and tokens:
                self.borrowers[owner] = request.request_id
            if extra:
                self.spare[owner] -= extra
            self.left[owner] -= tokens - extra
            if self.below:
                self.below[owner] = max(0, self.below[owner] - tokens)
            if self.left[owner] <= 0 and (not self.spare or self.spare[owner] <= 0):
                self.full.add(owner)
            if short and not borrowed:
                self.demand[owner] = max(0, self.demand[owner] - tokens)
            elif self.tails and not borrowed:
                self.crept[owner] += tokens
        else:
            # Mirror the runtime's preference for the least loaded chip. Admission only estimates
            # the split. The engine still owns placement and validates each launch.
            remaining = tokens
            while remaining:
                chip = max(range(len(self.left)), key=self.left.__getitem__)
                piece = min(remaining, self.left[chip], 4)
                self.left[chip] -= piece
                remaining -= piece
        return tokens

    def _get_new_block_ids_to_zero(self) -> list[int] | None:
        self._prefetch_kvs()
        return super()._get_new_block_ids_to_zero()  # pyright: ignore[reportAttributeAccessIssue]

    def _stage_prefetch(self, request: Request, manager: Manager, connector: Any) -> str:
        scheduler = self._scheduler
        req_id, bs = request.request_id, scheduler.block_size
        blocks, local, request.shared_prefix_boundary, _ = scheduler._get_local_prefix_cache_hit(
            request
        )  # pyright: ignore[reportPrivateUsage]
        aligned = local - local % bs
        ext, load_async = connector.get_num_new_matched_tokens(request, aligned)
        if ext is None:
            return "miss"
        if scheduler.prefix_replay_tokens:
            ext, load_async = ext - ext % bs, load_async and ext >= bs
        if local != aligned and ext > local - aligned:
            blocks, local = manager.truncate_computed_blocks(blocks, aligned), aligned
        elif local != aligned:
            ext, load_async = 0, False
        computed = local + ext
        if 0 < computed <= scheduler.prefix_replay_tokens or not load_async or ext <= 0:
            self._prefetch_cold.add(req_id)
            return "cold"
        if (
            manager.allocate_slots(
                request,
                0,
                local,
                blocks,
                num_external_computed_tokens=ext,
                delay_cache_blocks=True,
                full_sequence_must_fit=scheduler.scheduler_reserve_full_isl,
                reserved_blocks=scheduler._inflight_prefill_reserved_blocks() + self._spec_blocks,  # pyright: ignore[reportPrivateUsage]
                has_scheduled_reqs=bool(scheduler.running),
                skip_zeroing_group_ids=connector.get_loaded_kv_cache_group_ids(request)
                if hasattr(connector, "get_loaded_kv_cache_group_ids")
                else (),
            )
            is None
        ):
            return "oom"
        if request.prefill_stats and request.num_preemptions <= 0:
            request.prefill_stats.set(
                num_prompt_tokens=request.num_prompt_tokens,
                num_local_cached_tokens=local,
                num_external_cached_tokens=ext,
            )
        connector.update_state_after_alloc(request, manager.get_blocks(req_id), ext)
        if scheduler.connector_prefix_cache_stats is not None and (q := request.num_tokens - local):
            scheduler.connector_prefix_cache_stats.record(
                num_tokens=q, num_hits=ext, preempted=request.num_preemptions > 0
            )
        manager.record_prefix_cache_stats(request, local)
        request.status, request.num_computed_tokens = RequestStatus.WAITING_FOR_REMOTE_KVS, computed
        scheduler._inflight_prefills.add(request)  # pyright: ignore[reportPrivateUsage]
        if scheduler.needs_kv_cache_zeroing and hasattr(scheduler, "_skip_zero_block_ids"):
            scheduler._skip_zero_block_ids.update(
                manager.get_zeroing_block_ids_in_range(req_id, local, computed)
            )  # pyright: ignore[reportPrivateUsage]
        scheduler.deferred_waiting.add(request)
        scheduler.kv_holding_waiting.add_request(request)
        return "ok"

    def _prefill_balance(self, chips: int, manager: Manager) -> bool:
        return not self.left and self.always and not self.tails and chips > 1 and not manager.parts

    def _seal_cohort(self, scheduler: VllmScheduler) -> None:
        waiting = scheduler.waiting
        if not isinstance(waiting, deque) or not waiting:
            return
        if self._cohort_ids:
            for req in waiting:
                if req.request_id in self._prefetch_cold:
                    continue
                if req.request_id in self._cohort_ids:
                    return
                break
        cold_head: list[Request] = []
        while waiting and waiting[0].request_id in self._prefetch_cold:
            cold_head.append(waiting.popleft())
        n = min(len(waiting), DEPTH_COHORT)
        self._cohort_last = n
        if n >= 2:
            batch = [waiting.popleft() for _ in range(n)]
            batch.sort(key=lambda r: r.num_prompt_tokens, reverse=not self._cohort_asc)
            self._cohort_asc = not self._cohort_asc
            self._cohort_ids = {r.request_id for r in batch}
            waiting.extendleft(reversed(batch))
        else:
            self._cohort_ids.clear()
        if cold_head:
            waiting.extendleft(reversed(cold_head))

    def _balance_prefill(self, scheduler: VllmScheduler) -> None:
        self._step_num += 1
        self._seal_cohort(scheduler)
        kv_q = scheduler.kv_holding_waiting
        if self._cohort_last >= DEPTH_COHORT // 2 or not isinstance(kv_q, deque) or len(kv_q) < 2:
            if self._kv_ready_since:
                self._kv_ready_since.clear()
            return
        ready = [r for r in kv_q if r.status is RequestStatus.WAITING]
        if len(ready) < 2:
            return
        loading = [r for r in kv_q if r.status is not RequestStatus.WAITING]
        step = self._step_num
        since = self._kv_ready_since
        ready_ids = {r.request_id for r in ready}
        for rid in list(since):
            if rid not in ready_ids:
                del since[rid]
        for rid in ready_ids:
            since.setdefault(rid, step)
        row_cap = self.rows or 1024
        anchor = max(
            (min(r.num_prompt_tokens, r.num_computed_tokens + row_cap) for r in scheduler.running),
            default=ready[0].num_prompt_tokens,
        )
        reserved = self._reserved_r1

        def order_key(req: Request) -> tuple[int, int, int]:
            if req.request_id == reserved:
                return (-1, 0, 0)
            depth = req.num_prompt_tokens
            aged = 0 if step - since[req.request_id] >= DEPTH_MAX_AGE else 1
            return (aged, 0, -depth) if depth <= anchor else (aged, 1, depth)

        ready.sort(key=order_key)
        kv_q.clear()
        kv_q.extend(ready)
        kv_q.extend(loading)

    def _prefetch_kvs(self) -> None:
        scheduler = self._scheduler
        self._restore_waiting(scheduler)
        manager, connector, chips = scheduler.kv_cache_manager, scheduler.connector, len(self.chips)
        decode_mode = bool(self.left)
        total_added, handoffs = self._admitted_total, self._admitted_handoff
        step_budget = chips if decode_mode else PREFETCH_PREFILL * chips
        handoff_budget = PREFETCH_STEP * chips
        if (
            not isinstance(manager, Manager)
            or connector is None
            or not scheduler.waiting
            or manager.parts
            or chips <= 0
            or (not decode_mode and total_added >= step_budget)
            or (
                decode_mode
                and (handoffs >= handoff_budget or self._retries[0] >= handoff_budget)
                and (total_added >= step_budget or self._retries[1] >= step_budget)
            )
            or scheduler._pause_state != PauseState.UNPAUSED
            or scheduler.reset_preempted_req_ids  # pyright: ignore[reportPrivateUsage]
        ):
            return
        balance_prefill = self._prefill_balance(chips, manager)
        if balance_prefill:
            self._seal_cohort(scheduler)
        target = self._prefetch_limit or min(PREFETCH_DEPTH, max(1, scheduler.max_num_running_reqs))
        owners, queue = manager.owners, manager.block_pool.free_block_queue
        wm = manager.watermark_blocks // max(1, len(queue.queues))
        buffered, fill_buf, handoff_buf = [0] * chips, [0] * chips, 0
        for req in scheduler.kv_holding_waiting:
            if (ow := owners.get(req.request_id)) is not None:
                buffered[ow] += 1
                if handed(req):
                    handoff_buf += 1
                else:
                    fill_buf[ow] += 1
        dec_rows = list(self._decode_rows(manager)) if decode_mode else []
        lim_dec = self.rows + HANDOFF_SLACK if decode_mode and self.rows is not None else 0

        def capped_set() -> set[int]:
            limit = min(dec_rows) + 1 if decode_mode else 0
            return {
                c
                for c in range(chips)
                if (not decode_mode and buffered[c] >= target)
                or (decode_mode and (dec_rows[c] > limit or (lim_dec and dec_rows[c] >= lim_dec)))
                or any(
                    queue.available(c, k) <= max(wm, (e - s) // 8)
                    for k, (s, e) in enumerate(queue.classes.places)
                )
            }

        capped, owning = capped_set(), self._owning
        skipped: deque[Request] = deque()
        misses, max_misses, scanned = 0, max(16, 4 * chips), 0
        max_scan = max(16, 4 * chips) if decode_mode else max(32, 8 * chips)
        try:
            while (
                scheduler.waiting
                and len(capped) < chips
                and (decode_mode or total_added < step_budget)
                and scanned < max_scan
            ):
                if (
                    decode_mode
                    and (handoffs >= handoff_budget or self._retries[0] >= handoff_budget)
                    and (total_added >= step_budget or self._retries[1] >= step_budget)
                ):
                    break
                req = scheduler.waiting.pop_request()
                req_id, scanned = req.request_id, scanned + 1
                is_long = bool(decode_mode and self.tails and not handed(req))
                if decode_mode and (
                    (
                        not is_long
                        and (handoffs >= handoff_budget or self._retries[0] >= handoff_budget)
                    )
                    or (is_long and (total_added >= step_budget or self._retries[1] >= step_budget))
                ):
                    skipped.appendleft(req)
                    continue
                if decode_mode and not is_long and handoff_buf >= HANDOFF_SLACK * chips:
                    skipped.appendleft(req)
                    continue
                req_capped = capped | (
                    {
                        c
                        for c in range(chips)
                        if self._long[c] >= self.max_prompt_pieces - 2 or fill_buf[c] >= target
                    }
                    if is_long
                    else set()
                )
                if (
                    len(req_capped) == chips
                    or req_id in self._prefetch_cold
                    or req.status is not RequestStatus.WAITING
                    or req.num_computed_tokens != 0
                    or bool(
                        (sp := getattr(req, "sampling_params", None)) is not None
                        and getattr(sp, "skip_reading_prefix_cache", False)
                    )
                    or bool(getattr(req, "skip_reading_prefix_cache", False))
                    or req.has_encoder_inputs
                    or req_id in manager.leases
                    or (req.num_stale_output_tokens and not req.drop_stale_output)
                    or scheduler._holds_kv_blocks(req)
                    or owning.asleep(req)  # pyright: ignore[reportPrivateUsage]
                ):
                    skipped.appendleft(req)
                    continue
                owner = owners.get(req_id)
                unowned = owner is None
                if unowned:
                    manager.closed = req_capped
                    owner = manager.owner(req)
                    if owner in req_capped:
                        hits = manager.hits(req)
                        if hits[owner] <= max(hits[c] for c in range(chips) if c not in req_capped):
                            manager.forget(req_id, keep_cache=True)
                            manager.barred = owner
                            owner = manager.owner(req)
                            manager.barred = None
                outcome = (
                    "miss"
                    if owner is None or owner in req_capped or req_id not in owners
                    else (
                        "oom"
                        if not owning.fits(req)
                        else self._stage_prefetch(req, manager, connector)
                    )
                )
                if outcome != "ok" or owner is None:
                    if unowned:
                        manager.forget(req_id, keep_cache=True)
                    if balance_prefill and outcome == "cold":
                        self._cohort_ids.discard(req_id)
                    skipped.appendleft(req)
                    if outcome == "oom" and owner is not None:
                        capped.add(owner)
                    elif outcome == "miss":
                        if decode_mode:
                            self._retries[is_long] += 1
                        misses += 1
                        if misses >= max_misses:
                            break
                    continue
                if balance_prefill:
                    self._cohort_ids.discard(req_id)
                    if not self._cohort_ids and scheduler.waiting:
                        self._seal_cohort(scheduler)
                buffered[owner] += 1
                if decode_mode and not is_long:
                    handoffs += 1
                    handoff_buf += 1
                    self._admitted_handoff = handoffs
                    dec_rows[owner] += 1
                else:
                    total_added += 1
                    self._admitted_total = total_added
                    if is_long:
                        fill_buf[owner] += 1
                capped = capped_set()
        finally:
            manager.barred, manager.closed = None, self.full
            if skipped:
                scheduler.waiting.prepend_requests(skipped)


class Scheduler(Budget, Owning, VllmScheduler):
    """vLLM's scheduler, allocating by owner, each chip's prompt rows budgeted."""


class AsyncScheduler(Budget, Owning, narrow.Scheduler):
    """vLLM's asynchronous scheduler, allocating by owner, each chip's prompt rows budgeted, a
    plain step's update narrowed."""
