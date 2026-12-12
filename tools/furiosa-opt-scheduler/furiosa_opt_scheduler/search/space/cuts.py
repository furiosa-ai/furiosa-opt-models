"""CutCandidate ADT, generic ParetoFrontier, pointwise step-DAG dominance, and ref inclusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

from ...ir.program import AxisCut, Engine, Op, ShapeKey, ShapeTemplate, Space, TensorSpec
from .dm_layout import dm_run_bytes
from .pareto import ParetoFrontier as ParetoFrontier


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    engine: Engine
    us: float
    deps: tuple[int, ...] = ()
    input_ports: tuple[int, ...] = ()
    pcie_bytes: int = 0
    hbm_bytes: int = 0
    switch_active: bool = False
    trf_half: int = -1


@dataclass(frozen=True, slots=True)
class BoundaryKey:
    in_keys: tuple[ShapeKey, ...]
    out_keys: tuple[ShapeKey, ...]


@dataclass(frozen=True, slots=True)
class CutCandidate:
    name: str
    op_name: str
    in_cuts: tuple[ShapeTemplate, ...]
    out_cuts: tuple[ShapeTemplate, ...]
    steps: tuple[Step, ...]
    output_steps: tuple[int, ...]
    sram_pages: int
    trf_kib: float
    vrf_kib: float
    tile_rows: int = 64
    buffering: int = 1
    policy_key: str = ""
    topology: str = ""
    source: str = "generated"
    loop_mode: str = "sequential"
    code_bytes: int = 0
    loop_axis: str = ""

    def __post_init__(self) -> None:
        if len(self.output_steps) != len(self.out_cuts):
            raise ValueError(f"{self.name}: output_steps length must match out_cuts")
        if self.steps and any(not (0 <= i < len(self.steps)) for i in self.output_steps):
            raise ValueError(f"{self.name}: output_steps index out of range")

    def boundary_key(self) -> BoundaryKey:
        ik = tuple(c.canonical_key() for c in self.in_cuts)
        return BoundaryKey(ik, tuple(c.canonical_key() for c in self.out_cuts))

    def step_skeleton(self) -> tuple[tuple[Engine, tuple[int, ...], tuple[int, ...]], ...]:
        return tuple((s.engine, s.deps, s.input_ports) for s in self.steps)

    def engine_us(self, engine: Engine) -> float:
        return sum(s.us for s in self.steps if s.engine == engine)

    def total_us(self) -> float:
        return sum(s.us for s in self.steps)

    def step_dp(self) -> list[float]:
        dp = [0.0] * len(self.steps)
        for i, st in enumerate(self.steps):
            dp[i] = max((dp[d] for d in st.deps if 0 <= d < i), default=0.0) + st.us
        return dp

    def cp_us(self) -> float:
        return max(self.step_dp()) if self.steps else 0.0

    def source_to_out(self, out_port: int) -> float:
        if not self.steps or not (0 <= out_port < len(self.output_steps)):
            return 0.0
        return self.step_dp()[self.output_steps[out_port]]

    def reach_from(self, in_port: int) -> list[float | None]:
        reach: list[float | None] = [None] * len(self.steps)
        for i, st in enumerate(self.steps):
            preds = [reach[d] for d in st.deps if 0 <= d < i and reach[d] is not None]
            best: float | None = max(preds) if preds else None  # type: ignore[type-var]
            if in_port in st.input_ports or (not st.input_ports and not st.deps and in_port == 0):
                best = max(0.0, best) if best is not None else 0.0
            if best is not None:
                reach[i] = best + st.us
        return reach

    def io_delay(self, in_port: int, out_port: int) -> float:
        if not self.steps or not (0 <= out_port < len(self.output_steps)):
            return 0.0
        res = self.reach_from(in_port)[self.output_steps[out_port]]
        return res if res is not None else 0.0

    def tail_delay(self, in_port: int) -> float:
        vals = [v for v in self.reach_from(in_port) if v is not None]
        return max(vals) if vals else 0.0


@dataclass(frozen=True, slots=True)
class DominanceWitness:
    op_name: str
    loser: str
    winner: str
    step_map: tuple[int, ...]


class PruneResult(NamedTuple):
    kept: tuple[CutCandidate, ...]
    witnesses: tuple[DominanceWitness, ...]


def make_candidate(
    name: str,
    op: Op,
    ic: tuple[ShapeTemplate, ...],
    oc: tuple[ShapeTemplate, ...],
    steps: tuple[Step, ...],
    sram: int = 2,
    trf: float = 0.0,
    vrf: float = 0.0,
    tr: int = 64,
    buf: int = 1,
    pkey: str = "",
    topo: str = "",
    lmode: str = "sequential",
) -> CutCandidate:
    ost = (max(0, len(steps) - 1),) * len(oc)
    head = (name, op.name, ic, oc, steps, ost, sram, trf, vrf)
    return CutCandidate(*head, tr, buf, pkey or name, topo, "generated", lmode)


def make_tpl(ts: TensorSpec | None, sp: Space, cuts: tuple[AxisCut, ...] = ()) -> ShapeTemplate:
    if ts is None:
        return ShapeTemplate(sp, "bf16", (), cuts, 512, 256)
    dims = tuple(ts.axes.items())
    rb = dm_run_bytes(dims, cuts, ts.dtype, sp)
    return ShapeTemplate(sp, ts.dtype, dims, cuts, 512, rb, False, ts.nbytes or None)


def infer_rows(ts: TensorSpec | None) -> int:
    if ts is None or not ts.axes:
        return 64
    return max(
        1,
        next(
            (ts.axes[k] for k in ("Rows", "B", "M", "D0") if k in ts.axes),
            next(iter(ts.axes.values())),
        ),
    )


def check_pointwise_dominance(
    w: CutCandidate,
    lo: CutCandidate,
    step_map: tuple[int, ...] | None = None,
    *,
    same_b: bool = False,
) -> tuple[int, ...] | None:
    if not same_b and w.boundary_key() != lo.boundary_key():
        return None
    if w.sram_pages > lo.sram_pages or w.trf_kib > lo.trf_kib + 1e-9:
        return None
    if w.vrf_kib > lo.vrf_kib + 1e-9 or w.code_bytes > lo.code_bytes:
        return None
    nw, nl = len(w.steps), len(lo.steps)
    if len(w.output_steps) != len(lo.output_steps) or nw > nl:
        return None
    if step_map is None and (
        w.cp_us() > lo.cp_us() + 1e-12 or w.total_us() > lo.total_us() + 1e-12
    ):
        return None
    if step_map is None and nw == nl and w.output_steps == lo.output_steps:
        if all(
            a.engine == b.engine
            and a.deps == b.deps
            and a.input_ports == b.input_ports
            and a.us <= b.us + 1e-12
            and a.pcie_bytes <= b.pcie_bytes
            and a.hbm_bytes <= b.hbm_bytes
            and (not a.switch_active or b.switch_active)
            and (a.trf_half < 0 or a.trf_half == b.trf_half)
            for a, b in zip(w.steps, lo.steps, strict=True)
        ):
            return tuple(range(nw))
    anc: list[set[int]] = [{i} for i in range(nl)]
    for i, st in enumerate(lo.steps):
        for d in st.deps:
            if 0 <= d < i:
                anc[i] |= anc[d]
    lp = [
        {p for k in anc[i] for p in (lo.steps[k].input_ports or (() if lo.steps[k].deps else (0,)))}
        for i in range(nl)
    ]

    def ok_pair(i: int, j: int) -> bool:
        a, b = w.steps[i], lo.steps[j]
        if a.engine != b.engine or a.us > b.us + 1e-12 or a.pcie_bytes > b.pcie_bytes:
            return False
        if a.hbm_bytes > b.hbm_bytes or (a.switch_active and not b.switch_active):
            return False
        if a.trf_half >= 0 and a.trf_half != b.trf_half:
            return False
        return (set(a.input_ports) if a.input_ports else ({0} if not a.deps else set())) <= lp[j]

    def ok_map(sm: tuple[int, ...]) -> bool:
        if len(sm) != nw or len(set(sm)) != nw:
            return False
        for i, j in enumerate(sm):
            if not (0 <= j < nl) or not ok_pair(i, j):
                return False
            if any(sm[d] not in anc[j] for d in w.steps[i].deps):
                return False
        return all(
            sm[wo] in anc[lo_o] for wo, lo_o in zip(w.output_steps, lo.output_steps, strict=True)
        )

    if step_map is not None:
        return step_map if ok_map(step_map) else None
    if nw == 0:
        return ()
    opts = [[j for j in range(nl) if ok_pair(i, j)] for i in range(nw)]
    if any(not o for o in opts):
        return None
    ch, used = [-1] * nw, [False] * nl

    def dfs(i: int) -> bool:
        if i == nw:
            return ok_map(tuple(ch))
        for j in opts[i]:
            if used[j] or any(ch[d] not in anc[j] for d in w.steps[i].deps if d < i):
                continue
            ch[i], used[j] = j, True
            if dfs(i + 1):
                return True
            used[j] = False
        ch[i] = -1
        return False

    return tuple(ch) if dfs(0) else None


def prune_dominated(candidates: Sequence[CutCandidate]) -> PruneResult:
    bks: dict[BoundaryKey, list[CutCandidate]] = {}
    for c in candidates:
        bks.setdefault(c.boundary_key(), []).append(c)
    kept, wits = [], []
    for grp in bks.values():
        if len(grp) == 1:
            kept.append(grp[0])
            continue
        survs: list[CutCandidate] = []
        for c in sorted(grp, key=lambda x: (x.cp_us(), x.total_us(), x.sram_pages, x.name)):
            hit = None
            for s in survs:
                if (sm := check_pointwise_dominance(s, c, same_b=True)) is not None:
                    hit = (s, sm)
                    break
            if hit is not None:
                wits.append(DominanceWitness(c.op_name, c.name, hit[0].name, hit[1]))
            else:
                survs.append(c)
        kept.extend(survs)
    return PruneResult(tuple(kept), tuple(wits))


def include_reference_mapping(
    candidates: Sequence[CutCandidate], ref: CutCandidate
) -> tuple[CutCandidate, ...]:
    return tuple(candidates) if any(c.name == ref.name for c in candidates) else (*candidates, ref)
