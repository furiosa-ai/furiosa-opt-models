"""CutCandidate representation, pointwise ordered-step DAG dominance, and reference inclusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ...ir.program import Engine, ShapeTemplate


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    engine: Engine
    us: float
    deps: tuple[int, ...] = ()
    input_ports: tuple[int, ...] = ()
    pcie_bytes: int = 0
    hbm_bytes: int = 0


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

    def __post_init__(self) -> None:
        if len(self.output_steps) != len(self.out_cuts):
            raise ValueError(f"{self.name}: output_steps length must match out_cuts")
        if self.steps:
            for idx in self.output_steps:
                if not (0 <= idx < len(self.steps)):
                    raise ValueError(f"{self.name}: output_steps index {idx} out of range")

    def engine_us(self, engine: Engine) -> float:
        return sum(s.us for s in self.steps if s.engine == engine)

    def total_us(self) -> float:
        return sum(s.us for s in self.steps)

    def cp_us(self) -> float:
        if not self.steps:
            return 0.0
        dp = [0.0] * len(self.steps)
        for i, st in enumerate(self.steps):
            best = max((dp[d] for d in st.deps if 0 <= d < i), default=0.0)
            dp[i] = best + st.us
        return max(dp)

    def source_to_out(self, out_port: int) -> float:
        if not self.steps or not (0 <= out_port < len(self.output_steps)):
            return 0.0
        target = self.output_steps[out_port]
        dp = [0.0] * len(self.steps)
        for i, st in enumerate(self.steps):
            dp[i] = max((dp[d] for d in st.deps if 0 <= d < i), default=0.0) + st.us
        return dp[target]

    def io_delay(self, in_port: int, out_port: int) -> float:
        """Exact longest step-DAG path from in_port consumers to output_steps[out_port]."""
        if not self.steps or not (0 <= out_port < len(self.output_steps)):
            return 0.0
        res = self._reach_from(in_port)[self.output_steps[out_port]]
        return res if res is not None else 0.0

    def tail_delay(self, in_port: int) -> float:
        """Exact longest step-DAG path from in_port consumers to any sink step."""
        vals = [v for v in self._reach_from(in_port) if v is not None]
        return max(vals) if vals else 0.0

    def _reach_from(self, in_port: int) -> list[float | None]:
        reach: list[float | None] = [None] * len(self.steps)
        for i, st in enumerate(self.steps):
            preds = [reach[d] for d in st.deps if 0 <= d < i and reach[d] is not None]
            best: float | None = max(preds) if preds else None  # type: ignore[type-var]
            if in_port in st.input_ports or (not st.input_ports and not st.deps and in_port == 0):
                best = max(0.0, best) if best is not None else 0.0
            if best is not None:
                reach[i] = best + st.us
        return reach


@dataclass(frozen=True, slots=True)
class DominanceWitness:
    op_name: str
    loser: str
    winner: str
    step_map: tuple[int, ...]


def _reach_matrix(steps: tuple[Step, ...]) -> list[set[int]]:
    n = len(steps)
    anc: list[set[int]] = [{i} for i in range(n)]
    for i, st in enumerate(steps):
        for d in st.deps:
            if 0 <= d < i:
                anc[i] |= anc[d]
    return anc


def _effective_ports(steps: tuple[Step, ...], anc: list[set[int]]) -> list[set[int]]:
    eff: list[set[int]] = []
    for i, _ in enumerate(steps):
        ports: set[int] = set()
        for k in anc[i]:
            st = steps[k]
            if st.input_ports:
                ports.update(st.input_ports)
            elif not st.deps:
                ports.add(0)
        eff.append(ports)
    return eff


def check_pointwise_dominance(
    winner: CutCandidate,
    loser: CutCandidate,
    step_map: tuple[int, ...] | None = None,
) -> tuple[int, ...] | None:
    """Verify or find an order-preserving injective step-DAG map proving winner <= loser."""
    if tuple(c.canonical_key() for c in winner.in_cuts) != tuple(
        c.canonical_key() for c in loser.in_cuts
    ):
        return None
    if tuple(c.canonical_key() for c in winner.out_cuts) != tuple(
        c.canonical_key() for c in loser.out_cuts
    ):
        return None
    if (
        winner.sram_pages > loser.sram_pages
        or winner.trf_kib > loser.trf_kib + 1e-9
        or winner.vrf_kib > loser.vrf_kib + 1e-9
    ):
        return None
    if len(winner.output_steps) != len(loser.output_steps):
        return None
    nw, nl = len(winner.steps), len(loser.steps)
    if nw > nl:
        return None
    l_anc = _reach_matrix(loser.steps)
    l_ports = _effective_ports(loser.steps, l_anc)

    def _valid_pair(i: int, j: int) -> bool:
        ws, ls = winner.steps[i], loser.steps[j]
        if ws.engine != ls.engine:
            return False
        if ws.us > ls.us + 1e-12 or ws.pcie_bytes > ls.pcie_bytes or ws.hbm_bytes > ls.hbm_bytes:
            return False
        w_ports = set(ws.input_ports) if ws.input_ports else ({0} if not ws.deps else set())
        return w_ports <= l_ports[j]

    def _check_map(smap: tuple[int, ...]) -> bool:
        if len(smap) != nw or len(set(smap)) != nw:
            return False
        for i, j in enumerate(smap):
            if not (0 <= j < nl) or not _valid_pair(i, j):
                return False
            for d in winner.steps[i].deps:
                if smap[d] not in l_anc[j]:
                    return False
        # Exact ordered output_steps contract (20/11 invariant: tuple order preserved!).
        for p_idx in range(len(winner.output_steps)):
            wj = smap[winner.output_steps[p_idx]]
            lj = loser.output_steps[p_idx]
            if wj not in l_anc[lj]:
                return False
        return True

    if step_map is not None:
        return step_map if _check_map(step_map) else None

    if nw == 0:
        return ()
    options = [[j for j in range(nl) if _valid_pair(i, j)] for i in range(nw)]
    if any(not opt for opt in options):
        return None

    chosen = [-1] * nw
    used = [False] * nl

    def _dfs(i: int) -> bool:
        if i == nw:
            return _check_map(tuple(chosen))
        for j in options[i]:
            if used[j]:
                continue
            if any(chosen[d] not in l_anc[j] for d in winner.steps[i].deps if d < i):
                continue
            chosen[i] = j
            used[j] = True
            if _dfs(i + 1):
                return True
            used[j] = False
        chosen[i] = -1
        return False

    return tuple(chosen) if _dfs(0) else None


def prune_dominated(
    candidates: Sequence[CutCandidate],
) -> tuple[tuple[CutCandidate, ...], tuple[DominanceWitness, ...]]:
    """Prune strictly dominated candidates, emitting verifiable pointwise DominanceWitnesses."""
    by_boundary: dict[tuple[object, ...], list[CutCandidate]] = {}
    for c in candidates:
        key = (
            tuple(x.canonical_key() for x in c.in_cuts),
            tuple(x.canonical_key() for x in c.out_cuts),
        )
        by_boundary.setdefault(key, []).append(c)

    kept: list[CutCandidate] = []
    witnesses: list[DominanceWitness] = []
    for group in by_boundary.values():
        ordered = sorted(group, key=lambda c: (c.cp_us(), c.total_us(), c.sram_pages, c.name))
        survivors: list[CutCandidate] = []
        for cand in ordered:
            dom_by: tuple[CutCandidate, tuple[int, ...]] | None = None
            for surv in survivors:
                smap = check_pointwise_dominance(surv, cand)
                if smap is not None:
                    dom_by = (surv, smap)
                    break
            if dom_by is not None:
                witnesses.append(
                    DominanceWitness(cand.op_name, cand.name, dom_by[0].name, dom_by[1])
                )
            else:
                survivors.append(cand)
        kept.extend(survivors)
    return tuple(kept), tuple(witnesses)


def include_reference_mapping(
    candidates: Sequence[CutCandidate], ref: CutCandidate
) -> tuple[CutCandidate, ...]:
    """Ensure a legal 3-port reference ShapeTemplate mapping is present before pruning."""
    existing = {c.name for c in candidates}
    if ref.name in existing:
        return tuple(candidates)
    return (*candidates, ref)
