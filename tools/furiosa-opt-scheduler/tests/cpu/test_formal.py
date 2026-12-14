"""Level 4 formal verification: Hypothesis fuzzing against independent brute-force oracles."""

from __future__ import annotations

import itertools
import math

from hypothesis import given, settings
from hypothesis import strategies as st

from furiosa_opt_scheduler.ir import ScheduleIr, VisaIr, work
from furiosa_opt_scheduler.ir.mapping import Broadcast, Scalar
from furiosa_opt_scheduler.ir.schedule import At, Dma, Operand, Run, Tu
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor
from furiosa_opt_scheduler.machine import Duration, Machine
from furiosa_opt_scheduler.optimization import (
    CspAllowed,
    CspCapacity,
    CspDemand,
    CspDuration,
    CspOptimal,
    CspPrecedence,
    CspProvenInfeasible,
    CspSpec,
    breakpoint_cover,
    collect_breakpoints,
    minimize,
    minimize_box,
    solve_csp,
)
from furiosa_opt_scheduler.search import Envelope, Optimal, solve
from furiosa_opt_scheduler.structures import (
    DemandSpan,
    longest_path,
    peak_load,
    reachable,
    toposort,
)


def bruteforce_csp(spec: CspSpec) -> int | None:
    """Exhaustive oracle returning minimum optimal `period` for a 1-shape `CspSpec`, or `None`."""
    n = spec.num_ops
    dur_map = {(d.operation, c): v for d in spec.durations for c, v in d.table}
    best: int | None = None
    for ch in itertools.product(*(range(len(r)) for r in spec.choice_shift_max)):
        if any(tuple(ch[o] for o in a.operations) not in a.tuples for a in spec.allowed):
            continue
        durs = tuple(dur_map[(i, ch[i])] for i in range(n))
        shift_ranges = (range(spec.choice_shift_max[i][ch[i]] + 1) for i in range(n))
        for sh in itertools.product(*shift_ranges):
            hi = min(sum(durs), best - 1) if best is not None else sum(durs)
            for per in range(max(durs, default=0), hi + 1):
                if feasible_period(spec, ch, sh, durs, per):
                    best = per
                    break
    return best


def feasible_period(
    spec: CspSpec,
    ch: tuple[int, ...],
    sh: tuple[int, ...],
    durs: tuple[int, ...],
    per: int,
) -> bool:
    """Returns True iff some integer start vector satisfies every precedence and capacity law."""
    for sts in itertools.product(*(range(per - d + 1) for d in durs)):
        ens = tuple(s + d for s, d in zip(sts, durs, strict=True))
        if any(
            ens[p.producer] - sts[p.consumer] > (sh[p.producer] - sh[p.consumer] + p.distance) * per
            for p in spec.precedences
        ):
            continue
        if all(check_cap_ticks(cap, ch, sts, ens, per) for cap in spec.capacities):
            return True
    return False


def check_cap_ticks(
    cap: CspCapacity,
    ch: tuple[int, ...],
    sts: tuple[int, ...],
    ens: tuple[int, ...],
    per: int,
) -> bool:
    """Checks one `CspCapacity` directly by summing active demand at every integer tick."""
    static = 0
    intervals: list[tuple[int, int, int]] = []
    for d in cap.demands:
        if d.choice is not None and (d.owner is None or ch[d.owner] != d.choice):
            continue
        if d.is_static:
            static += d.amount
        else:
            b = 0 if d.begin is None else sts[d.begin]
            e = per if not d.ends else max(ens[k] for k in d.ends)
            if e > b:
                intervals.append((b, e, d.amount))
    if static > cap.limit:
        return False
    return all(
        static + sum(a for b, e, a in intervals if b <= t < e) <= cap.limit for t in range(per)
    )


@st.composite
def random_csp_spec(draw: st.DrawFn) -> CspSpec:
    """Generates random 2-3 op DAGs with choices, shifts, precedences, capacities, and pairs."""
    n = draw(st.integers(2, 3))
    shift_max = tuple((draw(st.integers(0, 1)), draw(st.integers(0, 1))) for _ in range(n))
    durs = tuple(
        CspDuration(f"d{i}", i, 0, ((0, draw(st.integers(1, 3))), (1, draw(st.integers(1, 3)))))
        for i in range(n)
    )
    precs = tuple(
        CspPrecedence(f"p{i}_{j}", i, j, 0, draw(st.integers(0, 1)))
        for i in range(n)
        for j in range(i + 1, n)
        if draw(st.booleans())
    )
    caps: list[CspCapacity] = []
    if draw(st.booleans()):
        caps.append(
            CspCapacity(
                "eng", 0, 1, tuple(CspDemand(i, (i,), 1, choice=0, operation=i) for i in range(n))
            )
        )
    if draw(st.booleans()):
        lim = draw(st.integers(2, 4))
        dems = tuple(
            CspDemand(i, (i,), draw(st.integers(1, 2)), choice=c, operation=i)
            for i in range(n)
            for c in (0, 1)
        )
        caps.append(CspCapacity("cum", 0, lim, dems))
    if draw(st.booleans()):
        lim = draw(st.integers(1, 4))
        dems = tuple(
            CspDemand(None, (), draw(st.integers(0, 2)), choice=c, operation=i)
            for i in range(n)
            for c in (0, 1)
        )
        caps.append(CspCapacity("stat", 0, lim, dems))
    allowed: tuple[CspAllowed, ...] = ()
    if draw(st.booleans()):
        all_pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        picked = tuple(p for p in all_pairs if draw(st.booleans()))
        allowed = (CspAllowed("pair", (0, 1), tuples=picked),)
    return CspSpec(
        num_ops=n,
        num_shapes=1,
        choice_shift_max=shift_max,
        shape_floors=(10,),
        durations=durs,
        precedences=precs,
        capacities=tuple(caps),
        allowed=allowed,
        budget_seconds=2.0,
        scale=1000,
    )


@settings(max_examples=40, deadline=None)
@given(spec=random_csp_spec())
def test_csp_matches_bruteforce(spec: CspSpec) -> None:
    """`optimization.solve_csp` matches an independent brute-force oracle on objective & SAT."""
    oracle = bruteforce_csp(spec)
    result = solve_csp(spec)
    if oracle is None:
        assert isinstance(result, CspProvenInfeasible)
    else:
        assert isinstance(result, CspOptimal)
        assert result.shapes[0].period == oracle


@settings(max_examples=80, deadline=None)
@given(
    raw=st.lists(
        st.tuples(st.integers(0, 20), st.integers(0, 20), st.integers(0, 5)),
        max_size=10,
    ),
    period=st.one_of(st.none(), st.integers(1, 12)),
)
def test_interval_matches_discrete(raw: list[tuple[int, int, int]], period: int | None) -> None:
    """`structures.peak_load` equals exact integer-tick discrete summation at every `t`."""
    spans = tuple(DemandSpan(b, e, a) for b, e, a in raw)
    active = tuple(s for s in spans if s.amount > 0 and s.end > s.begin)
    if not active:
        expected = 0
    elif period is None:
        lo, hi = min(s.begin for s in active), max(s.end for s in active)
        expected = max(sum(s.amount for s in active if s.begin <= t < s.end) for t in range(lo, hi))
    else:
        ticks = [0] * period
        for s in active:
            for k in range(s.end - s.begin):
                ticks[(s.begin + k) % period] += s.amount
        expected = max(ticks)
    assert peak_load(spans, period=period) == expected


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(1, 7),
    edge_bits=st.data(),
    weights=st.lists(st.integers(1, 20), min_size=7, max_size=7),
)
def test_graph_matches_oracle(n: int, edge_bits: st.DataObject, weights: list[int]) -> None:
    """`toposort`, `reachable`, and `longest_path` match fixed-point and DFS DAG oracles."""
    nodes = tuple(range(n))
    edges = tuple(
        (i, j) for i in range(n) for j in range(i + 1, n) if edge_bits.draw(st.booleans())
    )
    order = toposort(nodes, edges)
    pos = {v: idx for idx, v in enumerate(order)}
    assert set(order) == set(nodes)
    assert all(pos[u] < pos[v] for u, v in edges)

    closure = {0}
    changed = True
    while changed:
        added = {v for u, v in edges if u in closure and v not in closure}
        changed = bool(added)
        closure |= added
    assert reachable((0,), edges) == frozenset(closure)

    adj: dict[int, list[int]] = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)

    def dfs(u: int) -> int:
        return weights[u] + max((dfs(v) for v in adj[u]), default=0)

    assert longest_path(nodes, edges, lambda u: float(weights[u])) == float(
        max(dfs(u) for u in nodes)
    )


def test_minimize_finds_optimum() -> None:
    """`minimize` and `minimize_box` recover true minima on convex 1D and 2D objectives."""
    x_star, f_star = minimize(lambda x: (x - 2.75) ** 2 + 1.5, -5.0, 10.0, tol=1e-5)
    assert abs(x_star - 2.75) < 1e-4
    assert abs(f_star - 1.5) < 1e-6

    vec = minimize_box(
        lambda v: (v[0] - 1.2) ** 2 + 3.0 * (v[1] + 0.4) ** 2,
        initial=(0.0, 0.0),
        bounds=((-2.0, 5.0), (-3.0, 3.0)),
        rounds=4,
        tol=1e-5,
    )
    assert abs(vec[0] - 1.2) < 1e-4
    assert abs(vec[1] + 0.4) < 1e-4


def test_sawtooth_cover_bounds() -> None:
    """`breakpoint_cover` guarantees bounded relative regret on non-monotonic sawtooth curves."""

    def eval_lower(x: int) -> float:
        return math.ceil(x / 16) * 18.0 + (200.0 if x > 48 else 0.0)

    def eval_upper(x: int) -> float:
        return math.ceil(x / 32) * 34.0 + 4.0

    pts = collect_breakpoints(1, 96, periods=(16, 32), extra=(48, 49))
    split = breakpoint_cover((1, 96), eval_lower, eval_upper, breakpoints=pts, tolerance=0.05)
    assert not split.single_covers
    assert split.threshold == 48
    for x in range(1, 97):
        chosen = eval_lower(x) if x <= split.threshold else eval_upper(x)
        best = min(eval_lower(x), eval_upper(x))
        assert chosen <= best * (split.regret + 1e-6)


def test_schedule_invariance() -> None:
    """Permuting initial op order and unit placement yields identical optimal `solve` period."""
    one = Broadcast(size=1)
    el = Broadcast(size=4096)
    tensors = tuple(
        DmTensor(name=nm, scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=el)
        for nm in ("a", "b", "c")
    )
    visa = VisaIr(
        "inv",
        1,
        work.Graph(
            (
                work.Hbm("op_a", 4 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("op_b", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("op_c", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.SUB),
            ),
            (),
        ),
    )
    pos = (At(step=0),)
    op_a = (Operand(name="a"),)
    base_runs = (
        Run(
            bind="a", op="Load", named="op_a", position=pos, operands=(), output="a", dma=Dma.TENSOR
        ),
        Run(bind="b", op="Comp", named="op_b", position=pos, operands=op_a, output="b", tu=Tu.MAIN),
        Run(bind="c", op="Comp", named="op_c", position=pos, operands=op_a, output="c", tu=Tu.SUB),
    )
    machine, env = Machine(), Envelope(())
    periods: set[int] = set()
    for perm in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        flipped = tuple(
            base_runs[i].model_copy(
                update={"tu": Tu.SUB if perm[0] == 1 and base_runs[i].tu else base_runs[i].tu}
            )
            for i in perm
        )
        sched = ScheduleIr(family="inv", chips=1, counts=(), tensors=tensors, body=flipped)
        out = solve(sched, visa, env, machine, Duration.parse("3s"))
        assert isinstance(out, Optimal)
        periods.add(round(out.certificate.regimes[0].assignment.shapes[0].period.nanoseconds))
    assert len(periods) == 1
