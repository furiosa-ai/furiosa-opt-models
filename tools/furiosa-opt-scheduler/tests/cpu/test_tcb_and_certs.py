"""Unit tests for TCB isolation, strict JSON certificate codec, and tamper rejection."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest

from furiosa_opt_scheduler.ir.program import (
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    SsaError,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.cert import (
    LeafRecord,
    VerdictStatus,
    certificate_from_json,
    certificate_to_json,
)
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.solve import solve_flat_exact
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, DominanceWitness, Step

PKG_ROOT = Path(__file__).resolve().parents[2] / "furiosa_opt_scheduler"


def test_tcb_proof_layer_has_zero_imports_from_solver() -> None:
    """Enforce strict TCB isolation: no module under search/proof/ may import search/solver/."""
    proof_dir = PKG_ROOT / "search" / "proof"
    for py_file in sorted(proof_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "solver" not in alias.name, f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "solver" not in mod, f"{py_file.name} imports from {mod}"
                for alias in node.names:
                    assert alias.name != "solver", f"{py_file.name} imports solver"


def _simple_prog() -> tuple[Program, dict[str, tuple[CutCandidate, ...]]]:
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    op = Op("op0", "ve", OpRole.VE, (0,), (1,))
    prog = Program("p", (0,), (1,), (op,), FrozenMapping(ts))
    tpl = ShapeTemplate(
        Space.DM, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=8192
    )
    c0 = CutCandidate(
        "fast", "op0", (tpl,), (tpl,), (Step("m", Engine.MAIN, 2.0, (), (0,)),), (0,), 1, 0.0, 1.0
    )
    c1 = CutCandidate(
        "slow", "op0", (tpl,), (tpl,), (Step("m", Engine.MAIN, 5.0, (), (0,)),), (0,), 1, 0.0, 1.0
    )
    return prog, {"op0": (c0, c1)}


def test_certificate_json_roundtrip_and_strict_rejections() -> None:
    m = Machine()
    prog, doms = _simple_prog()
    cert = solve_flat_exact(prog, doms, m)
    raw_str = certificate_to_json(cert)
    reloaded = certificate_from_json(raw_str)
    assert reloaded == cert

    # Reject bool-as-int / bool-as-float.
    obj = json.loads(raw_str)
    obj["chips"] = True
    with pytest.raises(SsaError, match="must be int"):
        certificate_from_json(json.dumps(obj))

    # Reject NaN / Inf.
    with pytest.raises(SsaError, match="non-finite"):
        certificate_from_json(raw_str.replace("2.0", "NaN", 1))

    # Reject 10**400 OverflowError cleanly as SsaError!
    big_json = raw_str.replace(
        f'"lower_bound_us": {cert.lower_bound_us}', f'"lower_bound_us": {"9" * 400}'
    )
    with pytest.raises(SsaError, match="overflow"):
        certificate_from_json(big_json)


def test_verifier_catches_tampered_lb_ub_leaf_cover_and_dominance() -> None:
    m = Machine()
    prog, doms = _simple_prog()
    cert = solve_flat_exact(prog, doms, m)
    assert verify_certificate(prog, cert, doms, m).status == VerdictStatus.PROVEN_OPTIMAL

    # Inflated LB rejected.
    bad_lb = replace(cert, lower_bound_us=99.0)
    assert not verify_certificate(prog, bad_lb, doms, m).verified

    # Wrong UB rejected.
    bad_ub = replace(cert, upper_bound_us=1.0)
    assert not verify_certificate(prog, bad_ub, doms, m).verified

    # Incomplete B&B leaf cover rejected (only covers "fast", omits "slow").
    bad_cov = replace(cert, leaves=(LeafRecord((("op0", "fast"),), 2.0, "evaluated"),))
    v_cov = verify_certificate(prog, bad_cov, doms, m)
    assert not v_cov.verified and any("incomplete" in r for r in v_cov.reasons)

    # Forged dominance witness claiming slow <= fast rejected.
    bad_wit = replace(cert, dominance_witnesses=(DominanceWitness("op0", "fast", "slow", (0,)),))
    v_wit = verify_certificate(prog, bad_wit, doms, m)
    assert not v_wit.verified and any("dominance witness" in r for r in v_wit.reasons)
