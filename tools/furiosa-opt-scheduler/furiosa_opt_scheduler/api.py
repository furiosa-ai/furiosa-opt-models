"""Pure functional Python API over frozen value types (zero file writes)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cost import diagnose as diagnose, ratchet as ratchet
from .cost.attribute import Attribution, attribute_boundaries
from .cost.interval import IntervalBound
from .ir.program import Engine, FrozenMapping, Program, SsaError
from .ir.rlir import RlirAudit, RlirGraph, audit_rlir, load_rlir
from .ir.trace import TraceData
from .ir.visa import load_program
from .ir.visa_transform import transform_visa_program
from .machine.spec import Machine
from .search.codegen.emit import emit_contraction_table, emit_generated_rust, emit_schedule
from .search.codegen.emit_types import EmitOptions as EmitOptions, OpBinding as OpBinding
from .search.codegen.refine import Refinement, classify_counterexample
from .search.codegen.schedule_ir import (
    ScheduleIr as ScheduleIr,
    build_schedule_ir as build_schedule_ir,
    emit_rust_via_core_cli as emit_rust_via_core_cli,
    parse_schedule_json as parse_schedule_json,
)
from .search.proof import liveness as liveness, rlir_verify as rv
from .search.proof.cert import HierarchicalCertificate, ProofCertificate, Verdict, WaitVerdict
from .search.proof.interval import prove_certificate_interval
from .search.proof.verify import verify_certificate
from .search.proof.waits import verify_wait_elision
from .search.solver.solve import solve_flat_exact, solve_hierarchical_exact
from .search.space.fold_decompose import FoldMode, prepare_program
from .search.space.ops import populate_all
from .search.space.overlap import (
    microbatch_program as microbatch_program,
    sequence_parallel_program as sequence_parallel_program,
)
from .search.space.search_vars import (
    OpSearchBinding as OpSearchBinding,
    SearchAxis as SearchAxis,
    SearchVarSpec as SearchVarSpec,
    SixAxisProgramSpace as SixAxisProgramSpace,
    describe_program_search_space,
    six_axis_catalog as six_axis_catalog,
)

DefectKind, RlirDefect, RlirVerdict = rv.DefectKind, rv.RlirDefect, rv.RlirVerdict
verify_rlir, transform_visa = rv.verify_rlir, transform_visa_program


@dataclass(frozen=True, slots=True)
class Source:
    path: Path | None = None
    data: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SearchSpec:
    machine: Machine = field(default_factory=Machine)
    chips: int | None = None
    max_plans: int = 2000
    max_expansions: int = 5000
    trip_counts: FrozenMapping[str, float] = field(default_factory=lambda: FrozenMapping())
    exact_trips: FrozenMapping[str, float] | None = None
    prefix_duty: float | None = None
    order_mode: str = "dag"
    time_limit_s: float | None = None
    microbatch_factor: int = 1
    share_moe_weights: bool = True
    sequence_parallel: bool = False
    fold_mode: FoldMode = FoldMode.SINGLE

    def __post_init__(self) -> None:
        if self.microbatch_factor not in (1, 2):
            raise ValueError(f"microbatch_factor must be 1 or 2, got {self.microbatch_factor}")
        if self.time_limit_s is not None and self.time_limit_s <= 0.0:
            raise ValueError("time_limit_s must be positive")

    def effective_machine(self) -> Machine:
        return self.machine.with_chips(self.chips) if self.chips is not None else self.machine

    def prepare(self, program: Program) -> Program:
        return prepare_program(
            program,
            chips=self.effective_machine().chips,
            sequence_parallel=self.sequence_parallel,
            microbatch_factor=self.microbatch_factor,
            share_moe_weights=self.share_moe_weights,
            fold_mode=self.fold_mode,
        )


@dataclass(frozen=True, slots=True)
class Estimate:
    kind: str
    total_us: float
    engine_us: FrozenMapping[str, float]
    rlir_audit: RlirAudit | None = None


@dataclass(frozen=True, slots=True)
class Bound:
    lower_bound_us: float
    engine_lbs: FrozenMapping[str, float]
    binding_engine: str
    rlir_audit: RlirAudit | None = None


@dataclass(frozen=True, slots=True)
class Solution:
    program_name: str
    chosen: FrozenMapping[str, str]
    lower_bound_us: float
    upper_bound_us: float
    certificate: ProofCertificate | HierarchicalCertificate
    verdict: Verdict
    generated_rust: str
    contraction_table: str
    schedule_json: str = ""
    active_lower_bound_us: float = 0.0


@dataclass(frozen=True, slots=True)
class AttributionOptions:
    untraced_task_us: float | None = None
    host_wall_us: float | None = None
    abba_samples: tuple[float, float, float, float] | None = None
    expected_kernel: str | None = None


def load(source: Source) -> Program | RlirGraph:
    if source.path is not None:
        raw: Any = json.loads(Path(source.path).read_text(encoding="utf-8"))
        is_rlir = isinstance(raw, Mapping) and "commands" in raw
        return load_rlir(source.path) if is_rlir else load_program(raw)
    if source.data is not None:
        return load_rlir(source.data) if "commands" in source.data else load_program(source.data)
    raise SsaError("Source requires either path or data")


def run_rlir_audit(rlir: RlirGraph, spec: SearchSpec, trace: TraceData | None) -> RlirAudit:
    return audit_rlir(
        rlir,
        spec.effective_machine(),
        trip_counts=spec.trip_counts or None,
        trace=trace,
        exact_trips=spec.exact_trips,
        prefix_duty=spec.prefix_duty,
    )


def cert_engine_lbs(cert: ProofCertificate | HierarchicalCertificate) -> FrozenMapping[str, float]:
    return cert.engine_lbs if isinstance(cert, ProofCertificate) else cert.outer_engine_lbs


def estimate(
    target: Program | RlirGraph, spec: SearchSpec | None = None, trace: TraceData | None = None
) -> Estimate:
    s = spec or SearchSpec()
    if isinstance(target, RlirGraph):
        aud = run_rlir_audit(target, s, trace)
        return Estimate("rlir", aud.schedule_us, aud.engine_us, aud)
    sol = solve(target, s)
    return Estimate("program", sol.upper_bound_us, cert_engine_lbs(sol.certificate), None)


def bound(
    target: Program | RlirGraph, spec: SearchSpec | None = None, trace: TraceData | None = None
) -> Bound:
    s = spec or SearchSpec()
    if isinstance(target, RlirGraph):
        aud = run_rlir_audit(target, s, trace)
        es = (Engine.MAIN.value, Engine.DMA.value, Engine.COLLECTIVE.value)
        dom = max(es, key=lambda k: aud.engine_us.get(k, 0.0))
        return Bound(aud.schedule_us, aud.engine_us, dom, aud)
    sol = solve(target, s)
    eng = cert_engine_lbs(sol.certificate)
    return Bound(sol.lower_bound_us, eng, max(eng, key=lambda k: eng[k]) if eng else "Main", None)


def solve(program: Program, spec: SearchSpec | None = None) -> Solution:
    s = spec or SearchSpec()
    m, prog = s.effective_machine(), s.prepare(program)
    pack = populate_all(prog, m, chips=m.chips)
    fn = solve_hierarchical_exact if prog.has_hierarchy() else solve_flat_exact
    cert = fn(
        prog,
        pack.pruned,
        m,
        max_plans=s.max_plans,
        max_expansions=s.max_expansions,
        witnesses=pack.witnesses,
        chips=m.chips,
        order_mode=s.order_mode,
        time_limit_s=s.time_limit_s,
    )
    verdict = verify_certificate(prog, cert, pack.pruned, m, raw_domains=pack.raw)
    ord_, br_, ch = cert.op_order, cert.edge_bridges, s.chips or max(m.chips, prog.chips_hint)
    rust = emit_generated_rust(prog, cert.chosen, pack.pruned, op_order=ord_, edge_bridges=br_)
    sched = emit_schedule(prog, cert.chosen, pack.pruned, op_order=ord_, edge_bridges=br_, chips=ch)
    tbl = emit_contraction_table(prog, cert.chosen, pack.pruned)
    lb, ub, alb = cert.lower_bound_us, cert.upper_bound_us, cert.active_lower_bound_us
    return Solution(prog.name, cert.chosen, lb, ub, cert, verdict, rust, tbl, sched, alb)


def verify(
    target: Program | RlirGraph,
    certificate: ProofCertificate | HierarchicalCertificate | None = None,
    spec: SearchSpec | None = None,
) -> Verdict | WaitVerdict:
    if isinstance(target, RlirGraph):
        return verify_wait_elision(target)
    if certificate is None:
        raise SsaError("verifying a Program requires a ProofCertificate or HierarchicalCertificate")
    s = spec or SearchSpec()
    m, prog = s.effective_machine(), s.prepare(target)
    pack = populate_all(prog, m, chips=certificate.chips)
    return verify_certificate(prog, certificate, dict(pack.pruned), m, raw_domains=pack.raw)


def attribute(
    rlir: RlirGraph,
    trace: TraceData,
    program: Program | None = None,
    spec: SearchSpec | None = None,
    opts: AttributionOptions | None = None,
) -> Attribution:
    s, o = spec or SearchSpec(), opts or AttributionOptions()
    aud = run_rlir_audit(rlir, s, trace)
    if program is not None:
        sol = solve(program, s)
        fl, uv = sol.lower_bound_us, sol.upper_bound_us
    else:
        es = (Engine.MAIN, Engine.DMA, Engine.COLLECTIVE)
        fl, uv = max(aud.engine_us.get(e.value, 0.0) for e in es), aud.schedule_us
    return attribute_boundaries(
        floor_l_us=fl,
        u_visa_us=uv,
        rlir_audit=aud,
        trace=trace,
        rlir=rlir,
        untraced_task_us=o.untraced_task_us,
        host_wall_us=o.host_wall_us,
        abba_samples=o.abba_samples,
        expected_kernel=o.expected_kernel,
    )


def refine(
    program: Program,
    baseline_chosen: Mapping[str, str],
    edited_config: str,
    spec: SearchSpec | None = None,
    *,
    baseline_op_order: tuple[str, ...] | None = None,
    baseline_edge_bridges: Mapping[str, str] | None = None,
) -> Refinement:
    m = (spec or SearchSpec()).effective_machine()
    raw = populate_all(program, m, chips=m.chips).raw
    return classify_counterexample(
        program,
        baseline_chosen,
        edited_config,
        raw,
        m,
        baseline_op_order=baseline_op_order,
        baseline_edge_bridges=baseline_edge_bridges,
    )


def prove_interval_bounds(
    program: Program,
    solution: Solution,
    machine: Machine | SearchSpec | None = None,
) -> IntervalBound:
    """Prove l_phys <= min_x T_silicon(x) <= T_silicon(x*) <= u_phys under Machine.interval_pair."""
    if isinstance(machine, SearchSpec):
        m, prog = machine.effective_machine(), machine.prepare(program)
    elif isinstance(machine, Machine):
        m, prog = machine, program
    else:
        m, prog = Machine(chips=solution.certificate.chips), program
    return prove_certificate_interval(prog, solution.certificate, m)


def describe_search_space(program: Program, spec: SearchSpec | None = None) -> SixAxisProgramSpace:
    """Return the six-axis hardware search variable catalog and per-op bindings for a Program."""
    return describe_program_search_space(program, (spec or SearchSpec()).effective_machine())
