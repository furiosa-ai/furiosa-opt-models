"""RED->GREEN tests for Wave 39 DM # 256 padding, 256 B norm_dm_w256, and S1/S4 codegen fixes."""

from __future__ import annotations

from furiosa_opt_scheduler import api
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.mapping_expr import format_mapping_fields
from furiosa_opt_scheduler.search.codegen.module_blocks import CallItem, FoldItem, LiftEnv
from furiosa_opt_scheduler.search.codegen.module_emit import emit_lifted_items
from furiosa_opt_scheduler.search.codegen.module_groups import LiftedCall
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    ConvertStmt,
    ForStmt,
    RunStmt,
    ScheduleIr,
    ScheduleMapping,
    ScheduleParam,
    ScheduleStmt,
)
from furiosa_opt_scheduler.search.codegen.schedule_verify import verify_schedule_ir
from furiosa_opt_scheduler.search.space.dm_layout import (
    VRF_BANK_BYTES,
    norm_dm_vrf_bytes,
    norm_in_slice_dims,
)
from furiosa_opt_scheduler.search.space.ops import populate_all


def test_dm_mapping_pads_sub256_slice_expressions_and_keeps_256_untouched() -> None:
    """Every Space.DM mapping with slice product < 256 appends '# 256'; exact 256 stays bare."""
    # Single-axis slice product = 8 (< 256) with active_slices = 16 -> must pad to # 256.
    tpl_s8 = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 32), ("Hidden", 2048)),
        (
            AxisCut("Hidden", 2, "cluster"),
            AxisCut("Hidden", 4, "pe"),
            AxisCut("Hidden", 2, "slice"),
        ),
        active_slices=16,
    )
    fm_s8 = format_mapping_fields(tpl_s8, 32)
    assert fm_s8.slice == "Hidden % 1024 / 128 # 256"
    assert fm_s8.in_slice == "Rows, Hidden % 128"

    # Multi-axis slice product = 8 * 16 = 128 (< 256) -> bracketed group with # 256.
    tpl_s128 = ShapeTemplate(
        Space.DM,
        "bf16",
        (("DmRows", 128), ("Hidden", 2048)),
        (
            AxisCut("DmRows", 2, "cluster"),
            AxisCut("DmRows", 8, "slice"),
            AxisCut("Hidden", 16, "slice"),
        ),
        active_slices=256,
    )
    fm_s128 = format_mapping_fields(tpl_s128, 128)
    assert fm_s128.slice == "[DmRows % 64 / 8, Hidden / 128] # 256"

    # Exact slice product = 256 -> untouched without '#'.
    tpl_s256 = ShapeTemplate(
        Space.DM,
        "bf16",
        (("DmRows", 128), ("Hidden", 2048)),
        (
            AxisCut("DmRows", 2, "cluster"),
            AxisCut("DmRows", 16, "slice"),
            AxisCut("Hidden", 16, "slice"),
        ),
        active_slices=512,
    )
    fm_s256 = format_mapping_fields(tpl_s256, 128)
    assert fm_s256.slice == "DmRows % 64 / 4, Hidden / 128"
    assert "#" not in fm_s256.slice

    # Uncut DM with active_slices = 16 -> pads bare scalar slice with # 256; HBM stays '1'.
    tpl_uncut = ShapeTemplate(Space.DM, "bf16", (("Rows", 32), ("Hidden", 2048)), (), 16)
    assert format_mapping_fields(tpl_uncut, 32).slice == "16 # 256"
    tpl_hbm = ShapeTemplate(Space.HBM, "bf16", (("Rows", 32), ("Hidden", 2048)), (), 1)
    assert format_mapping_fields(tpl_hbm, 32).slice == "1"


def test_hidden_2048_norm_dm_exposes_and_selects_256b_contiguous_w256() -> None:
    """At Hidden=2048, norm_dm_w256 / norm_sub_dm_w256 fit 8 KiB VRF and avoid 32 B shatter."""
    rows, hidden, inter = 32, 2048, 512
    act_nb = rows * hidden * 2
    w_nb = hidden * inter
    sh = ContractionShape(rows, hidden, inter, fp8=True)
    ts = {
        0: TensorSpec(
            0, "x_in", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
        ),
        1: TensorSpec(
            1, "norm_out", Space.DM, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
        ),
        2: TensorSpec(
            2,
            "proj.weight",
            Space.HBM,
            "fp8",
            FrozenMapping({"Hidden": hidden, "Inter": inter}),
            w_nb,
            weight_bytes=w_nb,
            fp8=True,
        ),
        3: TensorSpec(
            3,
            "proj_out",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": rows, "Inter": inter}),
            rows * inter * 2,
            contraction=sh,
        ),
    }
    ops = (
        Op("post_norm", "rms_norm", OpRole.NORM, (0,), (1,)),
        Op("proj", "linear", OpRole.PROJ, (1, 2), (3,), shape=sh),
    )
    prog = Program("norm_2048_block", (0, 2), (3,), ops, FrozenMapping(ts), chips_hint=2)
    m = Machine(chips=2)

    pack = populate_all(prog, m, chips=2)
    by_name = {c.name: c for c in pack.raw["post_norm"]}
    assert "norm_dm_w256" in by_name
    assert "norm_sub_dm_w256" in by_name
    for nm in ("norm_dm_w256", "norm_sub_dm_w256"):
        tpl = by_name[nm].in_cuts[0]
        assert tpl.run_bytes == 256
        assert norm_in_slice_dims(tpl, by_name[nm].tile_rows).width == 128
        assert norm_dm_vrf_bytes(tpl, by_name[nm].tile_rows) <= VRF_BANK_BYTES
        fm = format_mapping_fields(tpl, by_name[nm].tile_rows)
        assert fm.slice == "Hidden % 1024 / 128 # 256"
        assert fm.in_slice == "Rows, Hidden % 128"

    sol = api.solve(prog, api.SearchSpec(machine=m, chips=2))
    chosen = by_name[sol.chosen["post_norm"]]
    assert chosen.in_cuts and chosen.in_cuts[0].space == Space.DM
    assert chosen.in_cuts[0].run_bytes == 256
    assert "w256" in chosen.name


def test_fold_carry_out_resolves_tdma_across_dm_to_hbm_and_keeps_noop_same_map() -> None:
    """Seam S1: FoldItem carry-out resolves Tdma for Dm->Hbm and Noop only for identical maps."""
    hbm_m = ScheduleMapping(
        name="HbmRowsHiddenCl1Sl1H000001",
        sequence="1",
        chip="1",
        cluster="1",
        slice="1",
        in_slice="Rows, Hidden",
    )
    dm_m = ScheduleMapping(
        name="DmRowsHiddenCl2Sl256H000002",
        sequence="1",
        chip="1",
        cluster="Hidden / 1024",
        slice="Hidden % 1024 / 128 # 256",
        in_slice="Rows, Hidden % 128",
    )
    op = Op("proj", "linear", OpRole.PROJ, (1,), (2,))
    fold = Fold(
        name="layers",
        axis="Layers",
        count=2,
        init=(0,),
        carry_in=(1,),
        carry_out=(2,),
        outputs=(3,),
        body=(op,),
    )
    call = LiftedCall(
        path="proj",
        ops=(op,),
        primary=op,
        in_vids=(1,),
        out_vids=frozenset((2,)),
        out_vid=2,
        stateful=False,
    )
    item = FoldItem(node=fold, body=(CallItem(call),))

    def run_fold(body_out_map: ScheduleMapping) -> list[ConvertStmt]:
        ctr = [0]

        def fresh(base: str, fb: str = "v", *, unused: bool = False) -> str:
            ctr[0] += 1
            return f"_{fb}_{ctr[0]}" if unused else f"{fb}_{ctr[0]}"

        def emit_call(c: LiftedCall, e: LiftEnv) -> list[ScheduleStmt]:
            e.names[2] = "body_out"
            e.maps[2] = body_out_map
            return [
                RunStmt(
                    bind="body_out",
                    path=c.path,
                    context="Main",
                    transfer="Noop",
                    state_expr="&mut ()",
                    args=[e.names[1]],
                )
            ]

        env = LiftEnv(names={0: "x_in"}, maps={0: hbm_m}, sigs={}, refs={0: False})
        stmts = emit_lifted_items((item,), env, emit_call, fresh, [])
        for_stmt = next(s for s in stmts if isinstance(s, ForStmt))
        return [s for s in for_stmt.body if isinstance(s, ConvertStmt) and s.assign]

    dm_to_hbm = run_fold(dm_m)
    assert len(dm_to_hbm) == 1
    assert dm_to_hbm[0].from_map == dm_m.name
    assert dm_to_hbm[0].to_map == hbm_m.name
    assert dm_to_hbm[0].transfer == "Tdma"

    same_map = run_fold(hbm_m)
    assert len(same_map) == 1
    assert same_map[0].transfer == "Noop"


def test_raw_visa_path_verifier_rejects_leaked_dot_attend_paths() -> None:
    """Seam S4: forbid_raw_visa_paths rejects leaked '<fqn>.attend' while keeping valid paths."""
    bad = ScheduleIr(
        fn_name="sched",
        model_type="M",
        state_type="()",
        params=[ScheduleParam(name="x", ty="usize")],
        stmts=[
            RunStmt(
                bind="y",
                path="models_decoder_attention_exact_1l_routed.attend",
                context="Main",
                transfer="Noop",
                state_expr="&mut ()",
                args=["x"],
            )
        ],
        result="y",
    )
    errs = verify_schedule_ir(bad, forbid_raw_visa_paths=True)
    assert any("raw vISA op path" in e and ".attend" in e for e in errs)

    good = ScheduleIr(
        fn_name="sched",
        model_type="M",
        state_type="()",
        params=[ScheduleParam(name="x", ty="usize")],
        stmts=[
            RunStmt(
                bind="y",
                path="attend",
                context="Main",
                transfer="Noop",
                state_expr="&mut ()",
                args=["x"],
            )
        ],
        result="y",
    )
    assert verify_schedule_ir(good, forbid_raw_visa_paths=True) == ()
