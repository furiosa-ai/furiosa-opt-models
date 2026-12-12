"""Frozen 5-engine clock lattice/monoid replacing raw 5-tuple indexing."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from ..ir.program import Engine, FrozenMapping

ENG_FIELD = {e: e.value.lower() for e in Engine}


@dataclass(frozen=True, slots=True)
class EngineClock:
    """Algebraic clock vector over the five RNGD execution engines."""

    main: float = 0.0
    dma: float = 0.0
    sub: float = 0.0
    collective: float = 0.0
    sync: float = 0.0

    def values(self) -> tuple[float, float, float, float, float]:
        return (self.main, self.dma, self.sub, self.collective, self.sync)

    def at(self, engine: Engine) -> float:
        return float(getattr(self, ENG_FIELD[engine]))

    def with_engine(self, engine: Engine, value: float) -> EngineClock:
        return replace(self, **{ENG_FIELD[engine]: value})

    def advance(self, engine: Engine, ready_us: float, duration_us: float) -> EngineClock:
        cur = self.at(engine)
        return self.with_engine(engine, (cur if cur > ready_us else ready_us) + duration_us)

    def add(self, engine: Engine, delta_us: float) -> EngineClock:
        return self.with_engine(engine, self.at(engine) + delta_us)

    def join_min(self, other: EngineClock) -> EngineClock:
        return EngineClock(*(min(a, b) for a, b in zip(self.values(), other.values(), strict=True)))

    def dominates(self, other: EngineClock, tol: float = 1e-9) -> bool:
        return all(a <= b + tol for a, b in zip(self.values(), other.values(), strict=True))

    def l1_distance(self, other: EngineClock) -> float:
        return sum(abs(a - b) for a, b in zip(self.values(), other.values(), strict=True))

    @property
    def makespan(self) -> float:
        return max(self.main, self.dma, self.sub, self.collective, self.sync)

    @property
    def total(self) -> float:
        return self.main + self.dma + self.sub + self.collective + self.sync

    def to_mapping(self) -> FrozenMapping[str, float]:
        return FrozenMapping({e.value: self.at(e) for e in ALL_ENGINES})


ZERO_CLOCK = EngineClock()
INF_CLOCK = EngineClock(float("inf"), float("inf"), float("inf"), float("inf"), float("inf"))
ALL_ENGINES: tuple[Engine, ...] = (
    Engine.MAIN,
    Engine.DMA,
    Engine.SUB,
    Engine.COLLECTIVE,
    Engine.SYNC,
)


@dataclass(frozen=True, slots=True)
class StreamInterval:
    start_us: float
    end_us: float
    nbytes: int = 0
    trf_half: int = -1


class SpanBuffers:
    """Mutable per-engine stream interval collectors for timeline simulation."""

    __slots__ = (
        "dma",
        "pcie",
        "main_sw",
        "sub_sw",
        "main_trf",
        "sub_trf",
        "main_all",
        "sram_xc",
        "gather_dm",
        "mcast_dm",
        "sub_vrf",
        "sub_dm",
    )

    def __init__(self) -> None:
        self.dma: list[StreamInterval] = []
        self.pcie: list[StreamInterval] = []
        self.main_sw: list[StreamInterval] = []
        self.sub_sw: list[StreamInterval] = []
        self.main_trf: list[StreamInterval] = []
        self.sub_trf: list[StreamInterval] = []
        self.main_all: list[StreamInterval] = []
        self.sram_xc: list[StreamInterval] = []
        self.gather_dm: list[StreamInterval] = []
        self.mcast_dm: list[StreamInterval] = []
        self.sub_vrf: list[StreamInterval] = []
        self.sub_dm: list[StreamInterval] = []


@dataclass(frozen=True, slots=True)
class EngineJob:
    release_us: float
    work_us: float


def jackson_engine_lb(clock_in: float, jobs: Sequence[EngineJob]) -> float:
    cur = clock_in
    for job in sorted((j for j in jobs if j.work_us > 0.0), key=lambda j: j.release_us):
        cur = (job.release_us if job.release_us > cur else cur) + job.work_us
    return cur


def jackson_clock(
    tin: tuple[float, ...],
    ends: Sequence[Sequence[float]],
    jobs: Sequence[Sequence[EngineJob | None]],
    idxs: Iterable[int],
) -> tuple[float, ...]:
    ix = tuple(idxs)
    out = []
    for e in range(5):
        jbs = [j for a in ix if (j := jobs[a][e]) is not None]
        mx_e = max((ends[a][e] for a in ix), default=tin[e])
        out.append(max(tin[e], mx_e, jackson_engine_lb(tin[e], jbs)))
    return tuple(out)


def resolve_carry_slots(
    op_outputs: Sequence[Sequence[int]],
    last_use: Mapping[int, int],
    ext_out: set[int],
    carry_aliases: Mapping[int, int] | None,
) -> dict[int, int]:
    """Map sound in-place Fold carry outputs onto their predecessor physical DM slot."""
    if not carry_aliases:
        return {}
    def_at = {v: i for i, outs in enumerate(op_outputs) for v in outs}
    slots: dict[int, int] = {}
    handed: set[int] = set()
    members: dict[int, list[int]] = {}
    for nv in sorted(carry_aliases, key=lambda v: (def_at.get(v, 10**9), v)):
        pv = carry_aliases[nv]
        if nv == pv or nv not in def_at or pv in handed:
            continue
        d_nv = def_at[nv]
        root = slots.get(pv, pv)
        slot_vids = members.setdefault(root, [root])
        if all(
            m not in ext_out and def_at.get(m, -1) < d_nv and last_use.get(m, -1) <= d_nv
            for m in slot_vids
        ):
            slots[nv] = root
            handed.add(pv)
            slot_vids.append(nv)
    return slots


def live_slot_pages(
    live: Iterable[int], tensor_pages: Mapping[int, int], slots: Mapping[int, int]
) -> int:
    if not slots:
        return sum(tensor_pages.get(v, 0) for v in live)
    by_slot: dict[int, int] = {}
    for v in live:
        pg = tensor_pages.get(v, 0)
        if pg > 0:
            s = slots.get(v, v)
            if pg > by_slot.get(s, 0):
                by_slot[s] = pg
    return sum(by_slot.values())


def peak_sram_liveness(
    op_working_pages: Sequence[int],
    op_inputs: Sequence[Sequence[int]],
    op_outputs: Sequence[Sequence[int]],
    tensor_pages: Mapping[int, int],
    *,
    external_outputs: Iterable[int] = (),
    cross_stage_pairs: Sequence[Sequence[int]] = (),
    external_inputs: Iterable[int] | None = None,
    carry_aliases: Mapping[int, int] | None = None,
) -> int:
    n = len(op_working_pages)
    if n == 0:
        return 0
    ext_out = set(external_outputs)
    ext_in = set(external_inputs) if external_inputs is not None else None
    last_use = {v: i for i, ins in enumerate(op_inputs) for v in ins}
    for v in ext_out:
        last_use[v] = n
    slots = resolve_carry_slots(op_outputs, last_use, ext_out, carry_aliases)
    produced = {v for outs in op_outputs for v in outs}
    live = {
        v
        for ins in op_inputs
        for v in ins
        if v not in produced and tensor_pages.get(v, 0) > 0 and (ext_in is None or v in ext_in)
    }
    snaps: list[set[int]] = []
    peak = live_slot_pages(live, tensor_pages, slots)
    for i in range(n):
        if ext_in is not None:
            live.update(v for v in op_inputs[i] if v not in produced and tensor_pages.get(v, 0) > 0)
        live.update(v for v in op_outputs[i] if tensor_pages.get(v, 0) > 0)
        snaps.append(set(live))
        peak = max(peak, op_working_pages[i] + live_slot_pages(live, tensor_pages, slots))
        live = {v for v in live if last_use.get(v, -1) > i or v in ext_out}
    for pair in cross_stage_pairs:
        a, b = pair[0], pair[1]
        if 0 <= a < n and 0 <= b < n:
            u = snaps[a] | snaps[b]
            peak = max(
                peak,
                op_working_pages[a] + op_working_pages[b] + live_slot_pages(u, tensor_pages, slots),
            )
    return peak
