"""Frozen 5-engine clock lattice/monoid replacing raw 5-tuple indexing."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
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


def pcie_dma_contention(
    pcie_spans: Sequence[StreamInterval],
    dma_spans: Sequence[StreamInterval],
    us_per_mib: float,
) -> float:
    """Two-pointer O(P + D) PCIe/HBM overlap contention over disjoint engine streams."""
    if not pcie_spans or not dma_spans or us_per_mib <= 0.0:
        return 0.0
    cont, j, m = 0.0, 0, len(dma_spans)
    for p in pcie_spans:
        if (pdur := p.end_us - p.start_us) <= 0.0:
            continue
        while j < m and dma_spans[j].end_us <= p.start_us:
            j += 1
        ov, k = 0.0, j
        while k < m and dma_spans[k].start_us < p.end_us:
            d = dma_spans[k]
            if (delta := min(p.end_us, d.end_us) - max(p.start_us, d.start_us)) > 0.0:
                ov += delta
            k += 1
        if ov > 0.0:
            cont += us_per_mib * (p.nbytes / 1_048_576.0) * min(1.0, ov / pdur)
    return cont


def pair_overlap_penalty(
    lhs: Sequence[StreamInterval],
    rhs: Sequence[StreamInterval],
    penalty_us: float,
    *,
    match_trf_half: bool = False,
) -> float:
    if not lhs or not rhs or penalty_us <= 0.0:
        return 0.0
    total = 0.0
    for a in lhs:
        adur = a.end_us - a.start_us
        if adur <= 0.0:
            continue
        for b in rhs:
            bdur = b.end_us - b.start_us
            if bdur <= 0.0:
                continue
            if match_trf_half and not (
                a.trf_half == b.trf_half or a.trf_half == 2 or b.trf_half == 2
            ):
                continue
            ov = min(a.end_us, b.end_us) - max(a.start_us, b.start_us)
            if ov > 0.0:
                total += penalty_us * min(1.0, ov / min(adur, bdur))
    return total


def stovrf_stretch_us(
    sub_vrf: Sequence[StreamInterval],
    sram_xc: Sequence[StreamInterval],
    stretch_mult: float,
) -> float:
    """Price Sub StoVrf stretch when concurrent StoS DMA contends on the DM read port."""
    if not sub_vrf or not sram_xc or stretch_mult <= 0.0:
        return 0.0
    total = 0.0
    for sv in sub_vrf:
        sdur = sv.end_us - sv.start_us
        if sdur <= 0.0:
            continue
        ov = sum(
            max(0.0, min(sv.end_us, xs.end_us) - max(sv.start_us, xs.start_us)) for xs in sram_xc
        )
        if ov > 0.0:
            total += stretch_mult * min(ov, sdur)
    return total


def gather_dm_penalty(
    main_all: Sequence[StreamInterval],
    gather_dm: Sequence[StreamInterval],
    stretch: float,
) -> float:
    """Price gather-vs-Main DM port overlap stretch."""
    if not main_all or not gather_dm or stretch <= 0.0:
        return 0.0
    total = 0.0
    for gs in gather_dm:
        ov = sum(
            max(0.0, min(ms.end_us, gs.end_us) - max(ms.start_us, gs.start_us)) for ms in main_all
        )
        if ov > 0.0:
            total += stretch * min(ov, gs.end_us - gs.start_us)
    return total


def mcast_dm_penalty(
    main_all: Sequence[StreamInterval],
    mcast_dm: Sequence[StreamInterval],
    tbps: float,
    min_bytes: int,
) -> float:
    """Price concurrent multicast DM-write port contention floor max(T_comp + B/BW, T_dma)."""
    if not main_all or not mcast_dm or tbps <= 0.0:
        return 0.0
    total = 0.0
    for ds in mcast_dm:
        ddur = ds.end_us - ds.start_us
        if ddur <= 0.0 or ds.nbytes < min_bytes:
            continue
        pen_full = ds.nbytes / (tbps * 1e6)
        for ms in main_all:
            ov = min(ms.end_us, ds.end_us) - max(ms.start_us, ds.start_us)
            if ov > 0.0:
                pen = pen_full * min(1.0, ov / ddur)
                extra = pen - max(0.0, ds.end_us - ms.end_us)
                if extra > 0.0:
                    total += extra
    return total


def sram_xc_penalty(
    main_all: Sequence[StreamInterval],
    sram_xc: Sequence[StreamInterval],
    stretch: Callable[[float, float], float],
) -> float:
    """Price Main-vs-cross-cluster SRAM DMA overlap contention via provided stretch model."""
    if not main_all or not sram_xc:
        return 0.0
    total = 0.0
    for ms in main_all:
        mdur = ms.end_us - ms.start_us
        for xs in sram_xc:
            ov = min(ms.end_us, xs.end_us) - max(ms.start_us, xs.start_us)
            if ov > 0.0:
                total += max(0.0, stretch(mdur, ov) - mdur)
    return total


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
