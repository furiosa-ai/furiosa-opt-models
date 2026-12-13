"""Regression tests for multi-guard unknown branches, lifter S4/S5/S6, and active RLIR/StoS laws."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler.ir.program import (
    Branch,
    BranchArm,
    ContractionShape,
    Engine,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import RlirCommand, RlirGraph
from furiosa_opt_scheduler.machine import dma_laws, link_laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.module_groups import extract_weight_fields
from furiosa_opt_scheduler.search.codegen.module_lift import lift_module_schedule
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    BranchStmt,
    ForStmt,
    RunStmt,
    ScheduleStmt,
    parse_schedule_json,
)
from furiosa_opt_scheduler.search.codegen.schedule_verify import verify_schedule_ir
from furiosa_opt_scheduler.search.proof.bound import compute_timeline_lb
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.proof.rlir_defects import DefectKind
from furiosa_opt_scheduler.search.proof.rlir_verify import detect_defects
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step
from furiosa_opt_scheduler.search.space.ops import populate_all


def dm_tpl(nbytes: int = 8192) -> ShapeTemplate:
    return ShapeTemplate(
        Space.DM, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=nbytes
    )


def dm_cand(name: str, op: str, us: float) -> CutCandidate:
    tpl = dm_tpl()
    return CutCandidate(
        name, op, (tpl,), (tpl,), (Step("m", Engine.MAIN, us, (), (0,)),), (0,), 1, 0.0, 1.0
    )


def all_run_paths(stmts: list[ScheduleStmt]) -> list[str]:
    out: list[str] = []
    for st in stmts:
        if isinstance(st, RunStmt):
            out.append(st.path)
        elif isinstance(st, ForStmt):
            out.extend(all_run_paths(st.body))
        elif isinstance(st, BranchStmt):
            out.extend(all_run_paths(st.then_body))
            out.extend(all_run_paths(st.else_body))
    return out


def test_twenty_empty_arm_guards_solve_and_preserve_unconditional_lb(tmp_path: Path) -> None:
    """20 empty-arm live guards collapse 2^20->1, keep non-zero unconditional LB, and pass CLI."""
    m = Machine()
    ts: dict[int, TensorSpec] = {
        0: TensorSpec(0, "x0", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "x1", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    nodes: list[Op | Branch] = [Op("uncond_op", "ve", OpRole.VE, (0,), (1,))]
    doms: dict[str, tuple[CutCandidate, ...]] = {"uncond_op": (dm_cand("u10", "uncond_op", 10.0),)}
    cur_v, nxt_v = 1, 2
    for gi in range(20):
        body_v, join_v = nxt_v, nxt_v + 1
        nxt_v += 2
        for v in (body_v, join_v):
            ts[v] = TensorSpec(
                v, f"t{v}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192
            )
        op_nm = f"guard_op_{gi}"
        op = Op(op_nm, "ve", OpRole.VE, (cur_v,), (body_v,))
        doms[op_nm] = (dm_cand(f"c{gi}", op_nm, 2.0),)
        arms = (BranchArm("skip", (), (cur_v,), True), BranchArm("live", (op,), (body_v,), True))
        nodes.append(Branch(f"guard_{gi}", arms, (join_v,), active_arm=None))
        cur_v = join_v

    prog = Program("twenty_guards", (0,), (cur_v,), tuple(nodes), FrozenMapping(ts))
    assert compute_timeline_lb(prog, doms, m) == pytest.approx(10.0, abs=1e-4)
    chosen = {nm: cs[0].name for nm, cs in doms.items()}
    rep = replay_program_primal(prog, chosen, doms, m)
    assert rep.timeline is not None and not rep.errors
    assert rep.timeline.makespan_us == pytest.approx(50.0, abs=1e-4)

    sh = ContractionShape(64, 256, 256, 1, fp8=True)
    ts_s: dict[int, TensorSpec] = {
        0: TensorSpec(0, "x0", Space.HBM, "e4m3", FrozenMapping({"Rows": 64, "K": 256}), 16_384),
        1: TensorSpec(
            1, "w0", Space.HBM, "e4m3", FrozenMapping({"K": 256, "N": 256}), 65_536, 65_536
        ),
        2: TensorSpec(2, "h0", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32_768),
    }
    s_nodes: list[Op | Branch] = [Op("uncond_proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh)]
    cv_s, nv_s = 2, 3
    for gi in range(20):
        bv, jv = nv_s, nv_s + 1
        nv_s += 2
        for v in (bv, jv):
            ts_s[v] = TensorSpec(
                v, f"s{v}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32_768
            )
        op = Op(f"g_ve_{gi}", "ve", OpRole.VE, (cv_s,), (bv,))
        arms = (BranchArm("skip", (), (cv_s,), True), BranchArm("live", (op,), (bv,), True))
        s_nodes.append(Branch(f"g_{gi}", arms, (jv,), active_arm=None))
        cv_s = jv
    prog_s = Program("twenty_guards_proj", (0, 1), (cv_s,), tuple(s_nodes), FrozenMapping(ts_s))
    sol = fos.solve(prog_s, fos.SearchSpec(machine=m, chips=1))
    assert sol.verdict.verified
    assert sol.lower_bound_us > 0.0
    assert sol.lower_bound_us <= sol.upper_bound_us
    spec = parse_schedule_json(sol.schedule_json)
    assert verify_schedule_ir(spec, forbid_raw_visa_paths=True) == ()

    ir_path = tmp_path / "guards.json"
    cert_path = tmp_path / "guards.cert.json"
    s_dm = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 16}},
            "InSlice": {
                "Pair": {
                    "left": {"Symbol": {"symbol": "Rows", "size": 64}},
                    "right": {"Symbol": {"symbol": "N", "size": 64}},
                }
            },
        },
    }
    body_stmts: list[dict[str, object]] = [
        {
            "kind": {
                "TensorOp": {
                    "Dma": {
                        "args": {"output_shape": s_dm, "output_element_type": "Bfloat16"},
                        "input": 0,
                        "output": {"Fresh": {"result": 1}},
                    }
                }
            },
            "metadata": None,
        }
    ]
    cv, nv = 1, 10
    for _ in range(5):
        bv, jv = nv, nv + 1
        nv += 2
        body_stmts.append(
            {
                "kind": {
                    "Branch": {
                        "condition": {"Var": 2},
                        "tensor_phis": [{"lhs": jv, "rhs1": cv, "rhs2": bv}],
                        "then_branch": [],
                        "else_branch": [
                            {
                                "kind": {
                                    "TensorOp": {
                                        "Tu": {
                                            "args": {
                                                "sram_input_shape": s_dm,
                                                "sram_input_element_type": "Bfloat16",
                                                "output_shape": s_dm,
                                                "output_element_type": "Bfloat16",
                                                "ve_args": {},
                                            },
                                            "inputs": {"sram_input": cv, "vrf_inputs": []},
                                            "output": {"Fresh": {"result": bv}},
                                        }
                                    }
                                },
                                "metadata": None,
                            }
                        ],
                    }
                },
                "metadata": None,
            }
        )
        cv = jv
    body_stmts.append({"kind": {"Return": {"values": [cv]}}, "metadata": None})
    s_hbm = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 1}},
            "Partitioning": {"Broadcast": {"size": 1}},
            "InSlice": {
                "Pair": {
                    "left": {"Symbol": {"symbol": "Rows", "size": 64}},
                    "right": {"Symbol": {"symbol": "N", "size": 64}},
                }
            },
        },
    }
    raw_visa = {
        "functions": {
            "cli_guards": {
                "params": [
                    {"Tensor": {"decl": {"var": 0, "shape": s_hbm, "element_type": "Bfloat16"}}}
                ],
                "constants": {},
                "body": body_stmts,
            }
        },
        "launches": [["cli_guards", {"chip": 1}]],
    }
    ir_path.write_text(json.dumps(raw_visa), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "furiosa_opt_scheduler.cli",
            "solve",
            str(ir_path),
            "--chips",
            "1",
            "--emit-cert",
            str(cert_path),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    assert cert["lower_bound_us"] > 0.0
    assert cert["lower_bound_us"] <= cert["upper_bound_us"]


def test_five_nonempty_sequential_branches_pick_worst_work_while_static_fold_declines() -> None:
    """5 sequential non-empty branches (>max_combos=8) pick worst-work arms; static Fold fails."""
    m = Machine()
    ts: dict[int, TensorSpec] = {
        0: TensorSpec(0, "x0", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
    }
    nodes: list[Branch] = []
    doms: dict[str, tuple[CutCandidate, ...]] = {}
    cur_v, nxt_v = 0, 1
    for bi in range(5):
        vh, vl1, vl2, vj = nxt_v, nxt_v + 1, nxt_v + 2, nxt_v + 3
        nxt_v += 4
        for v in (vh, vl1, vl2, vj):
            ts[v] = TensorSpec(
                v, f"t{v}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192
            )
        h_op = Op(f"heavy_{bi}", "ve", OpRole.VE, (cur_v,), (vh,))
        l1 = Op(f"lit_a_{bi}", "ve", OpRole.VE, (cur_v,), (vl1,))
        l2 = Op(f"lit_b_{bi}", "ve", OpRole.VE, (vl1,), (vl2,))
        doms[h_op.name] = (dm_cand("h20", h_op.name, 20.0),)
        doms[l1.name] = (dm_cand("la1", l1.name, 1.0),)
        doms[l2.name] = (dm_cand("lb1", l2.name, 1.0),)
        arms = (BranchArm("then", (h_op,), (vh,), True), BranchArm("else", (l1, l2), (vl2,), True))
        nodes.append(Branch(f"seq_br_{bi}", arms, (vj,), active_arm=None))
        cur_v = vj

    prog = Program("five_nonempty", (0,), (cur_v,), tuple(nodes), FrozenMapping(ts))
    chosen = {nm: cs[0].name for nm, cs in doms.items()}
    rep = replay_program_primal(prog, chosen, doms, m)
    assert rep.timeline is not None and not rep.errors
    assert rep.timeline.makespan_us == pytest.approx(100.0, abs=1e-4)

    sol = fos.solve(prog, fos.SearchSpec(machine=m, chips=1))
    assert sol.verdict.verified
    assert sol.lower_bound_us <= sol.upper_bound_us

    # Static multi-trip Fold with alternating non-empty branch still fails closed.
    fts = {
        i: TensorSpec(i, f"f{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(6)
    }
    ibr = Branch(
        "alt_br",
        (
            BranchArm("then", (Op("fa", "ve", OpRole.VE, (1,), (2,)),), (2,), True),
            BranchArm("else", (Op("fb", "ve", OpRole.VE, (1,), (3,)),), (3,), True),
        ),
        (4,),
        active_arm=None,
    )
    fld = Fold("static_f", "k", 4, (0,), (1,), (4,), (5,), (ibr,), max_back_edge_pages=8)
    p_alt = Program("static_alt", (0,), (5,), (fld,), FrozenMapping(fts))
    d_alt = {"fa": (dm_cand("ca", "fa", 5.0),), "fb": (dm_cand("cb", "fb", 5.0),)}
    rep_alt = replay_program_primal(p_alt, {"fa": "ca", "fb": "cb"}, d_alt, m)
    assert rep_alt.timeline is None and bool(rep_alt.errors)


def test_lifter_closes_dot_attend_raw_fqn_and_paired_scale_hbm_fields() -> None:
    """S4/S5: lifter collapses paired *_sc raw-tensor owners and never emits .attend or raw FQN."""
    ts = {
        0: TensorSpec(0, "model.dp_attn.attn.wq_a", Space.HBM, "fp8", FrozenMapping({"N": 64}), 64),
        1: TensorSpec(
            1, "model.dp_attn.attn.wq_a_sc", Space.HBM, "f32", FrozenMapping({"N": 8}), 32
        ),
        2: TensorSpec(2, "x", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        3: TensorSpec(3, "q", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        4: TensorSpec(4, "kv", Space.HBM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        5: TensorSpec(5, "c_in", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        6: TensorSpec(6, "c_out", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        7: TensorSpec(7, "f_out", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        8: TensorSpec(8, "y", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
    }
    op_q = Op(
        "q_op",
        "tu",
        OpRole.VE,
        (2, 0, 1),
        (3,),
        attrs=FrozenMapping({"source": "ops/linear/mod.rs:10"}),
    )
    op_f = Op(
        "f_op",
        "tu",
        OpRole.VE,
        (5,),
        (6,),
        attrs=FrozenMapping({"source": "ops/attention/sparse/step.rs:10"}),
    )
    fld = Fold("crate::pkg::kernel.for_1", "k", 2, (3,), (5,), (6,), (7,), (op_f,))
    op_att = Op(
        "att_op",
        "tu",
        OpRole.VE,
        (7, 4),
        (8,),
        attrs=FrozenMapping({"source": "ops/attention/sparse/attend.rs:20"}),
    )
    prog = Program("crate::pkg::kernel", (0, 1, 2, 4), (8,), (op_q, fld, op_att), FrozenMapping(ts))
    wfs = extract_weight_fields(prog)
    assert wfs == {0: "dp_attn.attn", 1: "dp_attn.attn"}

    m = Machine(chips=1)
    pack = populate_all(prog, m, chips=1)
    sol = fos.solve(prog, fos.SearchSpec(machine=m, chips=1))
    assert sol.verdict.verified
    spec = lift_module_schedule(prog, sol.chosen, pack.pruned, chips=1)
    assert spec is not None
    assert verify_schedule_ir(spec, forbid_raw_visa_paths=True) == ()
    paths = all_run_paths(spec.stmts)
    assert not any(pt.endswith(".attend") for pt in paths)
    assert not any("crate" in pt or "::" in pt for pt in paths)
    assert not any(pt.startswith("dp_attn.attn.") for pt in paths)
    assert "dp_attn.attn" in paths


def test_active_single_pe_stos_48b_store_and_hw_rlir_defects() -> None:
    """1-PE StoS ~100 GB/s ceiling, 48B vs 768B store ranking, and 5 new RLIR defect checks."""
    m = Machine()
    u_1pe = link_laws.sram_tdma_copy(m, 2_684_354, source_pes=1)
    u_8pe = link_laws.sram_tdma_copy(m, 2_684_354, source_pes=8)
    assert 24.0 <= u_1pe <= 30.0
    assert u_8pe < u_1pe * 0.65

    # Active solver prefers HBM broadcast over 1-PE contiguous StoS when source_pes=1.
    ts = {
        0: TensorSpec(0, "src", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 5120}), 2_621_440),
        1: TensorSpec(1, "dst", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 5120}), 2_621_440),
    }
    op = Op(
        "bcast_1pe",
        "multicast",
        OpRole.MULTICAST,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {
                "custom_broadcast": True,
                "ring_size": 256,
                "packets": 1024,
                "tdma_broadcast_bytes": 2_621_440,
                "source_pes": 1,
            }
        ),
    )
    prog = Program("single_pe_stos", (0,), (1,), (op,), FrozenMapping(ts))
    sol = fos.solve(prog, fos.SearchSpec(machine=m, chips=1))
    assert sol.verdict.verified
    assert sol.chosen["bcast_1pe"] == "tdma_hbm_bcast"

    # 48 B/slice uncoalesced store loses sharply to 768 B/slice coalesced store.
    assert dma_laws.strided_sram_to_dram_store(
        m, 24_576, 768, active_slices=256
    ) < dma_laws.strided_sram_to_dram_store(m, 24_576, 48, active_slices=256)

    def mk(i: int, path: str, kind: str, name: str, end: int, detail: str) -> RlirCommand:
        return RlirCommand(i, path, kind, kind, name, 0, end, (), (), (), (), (), (), detail)

    cmds = (
        mk(0, "/loop/c0", "Main", "acc_tile", 10_000, "runtime_tile_acc=1"),
        mk(1, "/c1", "Dma", "hbm_rd", 14_300, "dram -> sram inner_run_bytes=64 repl_groups=4"),
        mk(2, "/c2", "Main", "seq_tu", 2_000, "padded_lane=8 inner_time=6"),
        mk(3, "/c3", "Main", "intra_red", 2_000, "non_reduce_vol=12"),
        mk(4, "/c4", "Main", "trf_live", 2_000, "live_trf_banks=3"),
    )
    found = {d.kind for d in detect_defects(RlirGraph("w45_checks", cmds), m)}
    assert {
        DefectKind.RUNTIME_TILE_ACC_STALL,
        DefectKind.STRIDED_HBM_READ_CLIFF,
        DefectKind.SEQ_ACCUM_1024,
        DefectKind.INTRA_REDUCE_VOL_8,
        DefectKind.MAX_2_LIVE_TRF,
    } <= found


def test_raw_weight_leaves_collapse_to_owning_module_and_active_guard_lb_is_sound() -> None:
    """Raw weight leaves collapse to owning Module; non_empty and active_lower_bound_us hold."""
    from furiosa_opt_scheduler.search.proof.cert import certificate_from_json, certificate_to_json

    raw_names = [
        ("model.comp.comp.wgate", "comp.comp"),
        ("model.comp.comp.wkv", "comp.comp"),
        ("model.group_router.router.gate_w", "group_router.router"),
        ("model.moe.gu", "moe"),
        ("model.moe.dn", "moe"),
        ("model.combine_a2a.w2", "combine_a2a"),
        ("model.combine_a2a.w2_sc", "combine_a2a"),
        ("model.attn.wq_b", "attn"),
        ("model.attn.wk_b", "attn"),
        ("model.attn.wv_b", "attn"),
        ("model.attn.wo_a", "attn"),
        ("model.mlp.w1", "mlp"),
        ("model.mlp.w3", "mlp"),
        ("model.mlp.w_gate", "mlp"),
        ("model.read.norm", "read.norm"),
        ("model.proj.q_a", "proj.q_a"),
        ("model.mlp.down", "mlp.down"),
        ("model.write.inject", "write.inject"),
    ]
    w_ts = {
        i: TensorSpec(i, nm, Space.HBM, "fp8", FrozenMapping({"N": 64}), 64)
        for i, (nm, _) in enumerate(raw_names)
    }
    x_id, s_id, y_id = 100, 101, 102
    w_ts[x_id] = TensorSpec(x_id, "x", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048)
    w_ts[s_id] = TensorSpec(
        s_id, "state.cache.mix_w", Space.HBM, "f32", FrozenMapping({"N": 64}), 256
    )
    w_ts[y_id] = TensorSpec(y_id, "y", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048)
    w_prog = Program(
        "raw_weight_collapse",
        tuple(range(len(raw_names))) + (x_id, s_id),
        (y_id,),
        (Op("use_all", "ve", OpRole.VE, (x_id, s_id, 0), (y_id,)),),
        FrozenMapping(w_ts),
    )
    got_wf = extract_weight_fields(w_prog)
    assert s_id not in got_wf
    for i, (_, exp_path) in enumerate(raw_names):
        assert got_wf[i] == exp_path

    m = Machine(chips=1)
    sh = ContractionShape(64, 256, 256, 1, fp8=True)

    def make_guarded(*, non_empty: bool) -> Program:
        ts_g: dict[int, TensorSpec] = {
            0: TensorSpec(
                0, "x0", Space.HBM, "e4m3", FrozenMapping({"Rows": 64, "K": 256}), 16_384
            ),
            1: TensorSpec(
                1, "w0", Space.HBM, "e4m3", FrozenMapping({"K": 256, "N": 256}), 65_536, 65_536
            ),
            2: TensorSpec(2, "h0", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32_768),
            3: TensorSpec(3, "j0", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32_768),
            4: TensorSpec(4, "h1", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32_768),
            5: TensorSpec(5, "j1", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 256}), 32_768),
        }
        op0 = Op("g_proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh)
        op1 = Op("g_ve", "ve", OpRole.VE, (3,), (4,))
        attrs = {"non_empty": True} if non_empty else {}
        br0 = Branch(
            "guard_0",
            (BranchArm("skip", (), (0,), True), BranchArm("live", (op0,), (2,), True)),
            (3,),
            active_arm=None,
            attrs=attrs,
        )
        br1 = Branch(
            "guard_1",
            (BranchArm("skip", (), (3,), True), BranchArm("live", (op1,), (4,), True)),
            (5,),
            active_arm=None,
            attrs=attrs,
        )
        return Program("all_guarded", (0, 1), (5,), (br0, br1), FrozenMapping(ts_g))

    sol_default = fos.solve(make_guarded(non_empty=False), fos.SearchSpec(machine=m, chips=1))
    assert sol_default.verdict.verified
    assert sol_default.lower_bound_us == 0.0
    assert sol_default.active_lower_bound_us > 0.0
    assert sol_default.active_lower_bound_us <= sol_default.upper_bound_us
    assert sol_default.certificate.active_lower_bound_us == sol_default.active_lower_bound_us
    roundtripped = certificate_from_json(certificate_to_json(sol_default.certificate))
    assert roundtripped == sol_default.certificate

    sol_active = fos.solve(make_guarded(non_empty=True), fos.SearchSpec(machine=m, chips=1))
    assert sol_active.verdict.verified
    assert sol_active.lower_bound_us > 0.0
    assert sol_active.lower_bound_us == pytest.approx(sol_default.active_lower_bound_us, rel=1e-4)
    assert sol_active.lower_bound_us <= sol_active.upper_bound_us
