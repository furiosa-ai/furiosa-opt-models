"""Pydantic v2 CLI boundary schemas and diagnose/admit gate runners."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError, model_validator

from . import api
from .cost import diagnose as diag_mod
from .ir.program import FrozenMapping, Program, SsaError
from .ir.rlir import RlirGraph
from .machine.spec import format_pydantic_error
from .search.codegen.module_lift import EmitOptions, apply_emit_options
from .search.codegen.schedule_ir import build_schedule_ir
from .search.proof import cert as ct
from .search.space.ops import populate_all

CLI_CFG = ConfigDict(frozen=True, extra="ignore", allow_inf_nan=False)


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class EmitOpts:
    fn_name: str | None = None
    model_type: str | None = None
    state_type: str | None = None
    input_type: str | None = None
    result_type: str | None = None
    module_lift: bool = True
    shift_fold_prefetch: bool = False

    def to_emit_options(self) -> EmitOptions:
        return EmitOptions(**asdict(self))


DEFAULT_EMIT_OPTS = EmitOpts()


class TripCountsIn(RootModel[dict[str, float]]):
    model_config = ConfigDict(allow_inf_nan=False)


class PhaseIn(BaseModel):
    model_config = CLI_CFG
    name: str
    floor: float
    opt: float
    cur: float
    rlir: float
    silicon: float
    noise: float = 0.0
    trusted: bool = True

    def to_phase(self) -> diag_mod.Phase:
        return diag_mod.Phase(
            self.name,
            self.floor,
            self.opt,
            self.cur,
            self.rlir,
            self.silicon,
            self.noise,
            self.trusted,
        )


class DiagnoseInput(BaseModel):
    model_config = CLI_CFG
    phases: list[PhaseIn] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def wrap_list(cls, data: Any) -> Any:
        return {"phases": data} if isinstance(data, list) else data


class AdmitInput(DiagnoseInput):
    targets: list[str] | None = None
    claimed: float | None = None


def parse_trips(raw: str | None) -> FrozenMapping[str, float]:
    if not raw:
        return FrozenMapping()
    text = Path(raw).read_text(encoding="utf-8") if Path(raw).exists() else raw
    try:
        return FrozenMapping(TripCountsIn.model_validate_json(text).root)
    except ValidationError as exc:
        raise SsaError(f"--trip-counts: {format_pydantic_error(exc)}") from exc


def read_json_file(path_text: str) -> str:
    p = Path(path_text)
    if not p.exists():
        raise SsaError(f"input JSON file not found: {path_text}")
    return p.read_text(encoding="utf-8")


def r4(x: float) -> float:
    return round(x, 4)


def emit_out(obj: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2))
    else:
        print("\n".join(f"{k}: {v}" for k, v in obj.items()))


def format_rlir_solve(res: api.Estimate, esol: api.Solution | None) -> dict[str, Any]:
    aud = res.rlir_audit
    ws = [
        {"category": w.category, "path": w.path, "source": w.source, "us": round(w.us, 3)}
        for w in (aud.walls[:10] if aud else ())
    ]
    b1 = [
        {"path": w.path, "source": w.source, "us": round(w.us, 3), "detail": w.detail}
        for w in (aud.bcast1_candidates if aud else ())
    ]
    out: dict[str, Any] = {
        "mode": "factual_rlir_audit",
        "schedule_us": r4(res.total_us),
        "engine_us": res.engine_us.to_dict(),
        "top_walls": ws,
        "bcast1_candidates": b1,
    }
    if esol is not None:
        out |= {
            "exact_lower_bound_us": r4(esol.lower_bound_us),
            "exact_upper_bound_us": r4(esol.upper_bound_us),
            "exact_verified": esol.verdict.verified,
            "exact_status": str(esol.verdict.status),
        }
    return out


def write_solve_artifacts(
    input_path: str,
    loaded: Program,
    sol: api.Solution,
    *,
    emit_rust: str | None,
    emit_schedule: str | None,
    emit_contractions: str | None,
    emit_cert: str | None,
    emit_visa: str | None,
    spec: api.SearchSpec | None = None,
    emit_opts: EmitOpts = DEFAULT_EMIT_OPTS,
) -> None:
    if emit_rust:
        Path(emit_rust).write_text(sol.generated_rust, encoding="utf-8")
    if emit_schedule:
        eo = emit_opts.to_emit_options()
        if not eo.module_lift and spec is not None:
            m, prog = spec.effective_machine(), spec.prepare(loaded)
            pack, c = populate_all(prog, m, chips=m.chips), sol.certificate
            ch = spec.chips or max(m.chips, prog.chips_hint)
            ir_s = build_schedule_ir(
                prog,
                c.chosen,
                pack.pruned,
                op_order=c.op_order,
                edge_bridges=c.edge_bridges,
                chips=ch,
                opts=eo,
            )
        else:
            ir_s = apply_emit_options(api.parse_schedule_json(sol.schedule_json), eo)
        txt = (
            api.emit_rust_via_core_cli(ir_s)
            if emit_schedule.endswith(".rs")
            else ir_s.model_dump_json(indent=2, exclude_none=True)
        )
        Path(emit_schedule).write_text(txt, encoding="utf-8")
    if emit_contractions:
        Path(emit_contractions).write_text(sol.contraction_table, encoding="utf-8")
    if emit_cert:
        Path(emit_cert).write_text(ct.certificate_to_json(sol.certificate), encoding="utf-8")
    if emit_visa:
        raw_in: Any = json.loads(Path(input_path).read_text(encoding="utf-8"))
        if not isinstance(raw_in, dict) or not isinstance(raw_in.get("functions"), dict):
            raise SsaError("--emit-visa requires a --dump-visa Program JSON")
        fn_obj = raw_in["functions"].get(loaded.name)
        n_stmts = (
            len(fn_obj["body"])
            if isinstance(fn_obj, dict) and isinstance(fn_obj.get("body"), list)
            else 0
        )
        out_v = api.transform_visa(raw_in, fn_name=loaded.name, op_order=list(range(n_stmts)))
        Path(emit_visa).write_text(json.dumps(out_v, indent=2), encoding="utf-8")


def format_attribution(a: api.Attribution) -> dict[str, Any]:
    e = a.envelope
    return {
        "status": str(a.status),
        "floor_l_us": r4(a.floor_l_us),
        "u_visa_us": r4(a.u_visa_us),
        "w_wall_us": r4(a.w_wall_us),
        "t_rlir_us": r4(a.t_rlir_us),
        "t_image_us": r4(a.t_image_us),
        "lost_hits": e.lost_hits,
        "blind_spot_us": r4(e.blind_spot_us),
        "kernel_mismatch": e.kernel_mismatch,
        "warnings": list(a.warnings),
    }


def ensure_rlir(loaded: Program | RlirGraph) -> RlirGraph:
    if not isinstance(loaded, RlirGraph):
        raise SsaError("--wait-elision requires an RLIR structure JSON")
    return loaded


def run_diagnose(input_path: str, tol: float) -> int:
    try:
        doc = DiagnoseInput.model_validate_json(read_json_file(input_path))
        st = diag_mod.Step.run([p.to_phase() for p in doc.phases], tol=tol)
    except ValidationError as exc:
        raise SsaError(format_pydantic_error(exc)) from exc
    except ValueError as exc:
        raise SsaError(str(exc)) from exc
    t = st.totals
    findings = []
    for f in st.findings:
        g = f.gap
        gap = {
            "solver": round(g.solver, 4),
            "kernel": round(g.kernel, 4),
            "compiler": round(g.compiler, 4),
            "law": round(g.law, 4),
            "residual": round(g.residual(f.phase), 9),
        }
        findings.append(
            {
                "name": f.name,
                "action": str(f.action),
                "gain": round(f.gain, 4),
                "reason": f.reason,
                "gap": gap,
            }
        )
    out = {
        "contradicted": st.contradicted,
        "totals": {
            "silicon": round(t.silicon, 4),
            "floor": round(t.floor, 4),
            "kernel": round(t.kernel, 4),
            "compiler": round(t.compiler, 4),
            "law": round(t.law, 4),
        },
        "targets": [
            {"name": f.name, "action": str(f.action), "gain": round(f.gain, 4), "reason": f.reason}
            for f in st.targets
        ],
        "findings": findings,
    }
    print(json.dumps(out, indent=2))
    return 2 if st.contradicted else 0


def run_admit(input_path: str, targets: str | None, claimed: float | None, tol: float) -> int:
    try:
        doc = AdmitInput.model_validate_json(read_json_file(input_path))
    except ValidationError as exc:
        raise SsaError(format_pydantic_error(exc)) from exc
    t_list = (
        [s.strip() for s in targets.split(",") if s.strip()] if targets is not None else doc.targets
    )
    c_val = claimed if claimed is not None else doc.claimed
    if t_list is None or c_val is None:
        raise SsaError("admit requires 'targets' (--targets) and 'claimed' (--claimed)")
    try:
        prop = diag_mod.Step.run([p.to_phase() for p in doc.phases], tol=tol).admit(t_list, c_val)
    except ValueError as exc:
        raise SsaError(str(exc)) from exc
    out = {
        "admitted": prop.admitted,
        "status": str(prop.status),
        "targets": list(prop.targets),
        "claimed": round(prop.claimed, 4),
        "ceiling": round(prop.ceiling, 4),
        "reason": prop.reason,
    }
    print(json.dumps(out, indent=2))
    return 0 if prop.admitted else 2
