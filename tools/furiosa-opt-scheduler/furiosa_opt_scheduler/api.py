"""Layer 5: pure functional Python API over frozen value types (zero file writes)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cost.attribute import Attribution, attribute_boundaries
from .ir.program import Engine, FrozenMapping, Program, SsaError
from .ir.rlir import RlirAudit, RlirGraph, audit_rlir, load_rlir
from .ir.trace import TraceData
from .ir.visa import load_program
from .machine.spec import Machine
from .search.codegen.emit import emit_contraction_table, emit_rust_config
from .search.codegen.refine import Refinement, classify_counterexample
from .search.proof.cert import HierarchicalCertificate, ProofCertificate, Verdict, WaitVerdict
from .search.proof.verify import verify_certificate
from .search.proof.waits import verify_wait_elision
from .search.solver.bnb import solve_flat_exact
from .search.solver.hier import solve_hierarchical_exact
from .search.space.ops import populate_all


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


@dataclass(frozen=True, slots=True)
class AttributionOptions:
    untraced_task_us: float | None = None
    host_wall_us: float | None = None
    abba_samples: tuple[float, float, float, float] | None = None
    expected_kernel: str | None = None


def _eff_machine(spec: SearchSpec) -> Machine:
    return spec.machine.with_chips(spec.chips) if spec.chips is not None else spec.machine


def load(source: Source) -> Program | RlirGraph:
    if source.path is not None:
        raw: Any = json.loads(Path(source.path).read_text(encoding="utf-8"))
        if isinstance(raw, Mapping) and "commands" in raw:
            return load_rlir(source.path)
        return load_program(raw)
    if source.data is not None:
        if "commands" in source.data:
            return load_rlir(source.data)
        return load_program(source.data)
    raise SsaError("Source requires either path or data")


def estimate(
    target: Program | RlirGraph,
    spec: SearchSpec | None = None,
    trace: TraceData | None = None,
) -> Estimate:
    s = spec or SearchSpec()
    m = _eff_machine(s)
    if isinstance(target, RlirGraph):
        aud = audit_rlir(
            target,
            m,
            trip_counts=s.trip_counts or None,
            trace=trace,
            exact_trips=s.exact_trips,
            prefix_duty=s.prefix_duty,
        )
        return Estimate("rlir", aud.schedule_us, aud.engine_us, aud)
    sol = solve(target, s)
    eng = (
        sol.certificate.engine_lbs
        if isinstance(sol.certificate, ProofCertificate)
        else sol.certificate.outer_engine_lbs
    )
    return Estimate("program", sol.upper_bound_us, eng, None)


def bound(
    target: Program | RlirGraph,
    spec: SearchSpec | None = None,
    trace: TraceData | None = None,
) -> Bound:
    s = spec or SearchSpec()
    m = _eff_machine(s)
    if isinstance(target, RlirGraph):
        aud = audit_rlir(
            target,
            m,
            trip_counts=s.trip_counts or None,
            trace=trace,
            exact_trips=s.exact_trips,
            prefix_duty=s.prefix_duty,
        )
        bind = max(
            (Engine.MAIN.value, Engine.DMA.value, Engine.COLLECTIVE.value),
            key=lambda k: aud.engine_us.get(k, 0.0),
        )
        return Bound(aud.schedule_us, aud.engine_us, bind, aud)
    sol = solve(target, s)
    eng = (
        sol.certificate.engine_lbs
        if isinstance(sol.certificate, ProofCertificate)
        else sol.certificate.outer_engine_lbs
    )
    bind = max(eng.keys(), key=lambda k: eng[k]) if eng else "Main"
    return Bound(sol.lower_bound_us, eng, bind, None)


def solve(program: Program, spec: SearchSpec | None = None) -> Solution:
    s = spec or SearchSpec()
    m = _eff_machine(s)
    domains, raw_domains, witnesses = populate_all(program, m, chips=m.chips)
    fn = solve_hierarchical_exact if program.has_hierarchy() else solve_flat_exact
    cert = fn(
        program,
        domains,
        m,
        max_plans=s.max_plans,
        max_expansions=s.max_expansions,
        witnesses=witnesses,
        chips=m.chips,
        order_mode=s.order_mode,
    )
    verdict = verify_certificate(program, cert, domains, m, raw_domains=raw_domains)
    return Solution(
        program.name,
        cert.chosen,
        cert.lower_bound_us,
        cert.upper_bound_us,
        cert,
        verdict,
        emit_rust_config(program, cert.chosen, domains),
        emit_contraction_table(program, cert.chosen, domains),
    )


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
    m = _eff_machine(s)
    domains, raw_domains, _ = populate_all(target, m, chips=certificate.chips)
    return verify_certificate(target, certificate, domains, m, raw_domains=raw_domains)


def attribute(
    rlir: RlirGraph,
    trace: TraceData,
    program: Program | None = None,
    spec: SearchSpec | None = None,
    opts: AttributionOptions | None = None,
) -> Attribution:
    s = spec or SearchSpec()
    o = opts or AttributionOptions()
    m = _eff_machine(s)
    aud = audit_rlir(
        rlir,
        m,
        trip_counts=s.trip_counts or None,
        trace=trace,
        exact_trips=s.exact_trips,
        prefix_duty=s.prefix_duty,
    )
    if program is not None:
        sol = solve(program, s)
        floor_l, u_visa = sol.lower_bound_us, sol.upper_bound_us
    else:
        floor_l = max(
            aud.engine_us.get(Engine.MAIN.value, 0.0),
            aud.engine_us.get(Engine.DMA.value, 0.0),
            aud.engine_us.get(Engine.COLLECTIVE.value, 0.0),
        )
        u_visa = aud.schedule_us
    return attribute_boundaries(
        floor_l_us=floor_l,
        u_visa_us=u_visa,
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
) -> Refinement:
    s = spec or SearchSpec()
    m = _eff_machine(s)
    _, raw_domains, _ = populate_all(program, m, chips=m.chips)
    return classify_counterexample(program, baseline_chosen, edited_config, raw_domains, m)
