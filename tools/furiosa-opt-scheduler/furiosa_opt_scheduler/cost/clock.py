"""Frozen 5-engine clock lattice/monoid replacing raw 5-tuple indexing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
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
