"""RED->GREEN verification for Wave 38 run_bytes accuracy and 256 B-contiguous DM selection."""

from __future__ import annotations

from dataclasses import replace

from furiosa_opt_scheduler import api
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.schedule_ir import ConvertStmt
from furiosa_opt_scheduler.search.space import translayout
from furiosa_opt_scheduler.search.space.cuts import make_tpl
from furiosa_opt_scheduler.search.space.dm_layout import (
    dm_physical_copies,
    dm_run_bytes,
    make_cut_tpl,
    row_partition_cuts,
    width_256b_cuts,
    width_partition_cuts,
)
from furiosa_opt_scheduler.search.space.moe_profiles import regime_cuts, w256_regime_cuts
from furiosa_opt_scheduler.search.space.ops import populate_all


def build_hbm_moe_r32(*, out_space: Space = Space.HBM, chips: int = 2) -> Program:
    rows, hidden, experts, inter, top_k = 32, 2048, 256, 512, 8
    act_nb, rt_nb = rows * hidden * 2, rows * top_k * 4
    w_nb = experts * hidden * inter * 3 // max(1, chips)
    sh = ContractionShape(rows, hidden, inter, groups=experts, fp8=True)
    ts = {
        0: TensorSpec(
            0, "x_hbm", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
        ),
        1: TensorSpec(
            1,
            "experts.weight",
            Space.HBM,
            "fp8",
            FrozenMapping({"Experts": experts, "Hidden": hidden, "Inter": inter}),
            w_nb,
            weight_bytes=w_nb,
            fp8=True,
        ),
        2: TensorSpec(
            2, "routes", Space.DM, "bf16", FrozenMapping({"Rows": rows, "TopK": top_k}), rt_nb
        ),
        3: TensorSpec(
            3, "plan", Space.DM, "bf16", FrozenMapping({"Rows": rows, "TopK": top_k}), rt_nb
        ),
        4: TensorSpec(
            4,
            "experts_out",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "Hidden": hidden}),
            act_nb,
            contraction=sh,
        ),
        5: TensorSpec(
            5, "peer", Space.DM, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
        ),
        6: TensorSpec(
            6, "out", out_space, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
        ),
    }
    common = {
        "live_rows": rows,
        "experts": experts,
        "hidden": hidden,
        "inter": inter,
        "top_k": top_k,
    }
    ops = (
        Op(
            "router",
            "softmax_topk_router",
            OpRole.VE,
            (0,),
            (2,),
            attrs=FrozenMapping({**common, "moe_leaf": "router"}),
        ),
        Op(
            "route_plan",
            "route_plan",
            OpRole.VE,
            (2,),
            (3,),
            attrs=FrozenMapping({**common, "moe_leaf": "route_plan"}),
        ),
        Op(
            "experts",
            "grouped_expert_ffn",
            OpRole.PROJ,
            (0, 3, 1),
            (4,),
            shape=sh,
            attrs=FrozenMapping({**common, "moe_leaf": "ffn"}),
        ),
        Op(
            "combine_begin",
            "expert_combine",
            OpRole.PCIE,
            (4,),
            (5,),
            attrs=FrozenMapping(
                {**common, "moe_leaf": "combine", "phase": "begin", "pair_with": "combine"}
            ),
        ),
        Op(
            "combine_finish",
            "add_peer",
            OpRole.ADD,
            (4, 5),
            (6,),
            attrs=FrozenMapping({"phase": "finish", "pair_with": "combine"}),
        ),
    )
    return Program("atomic_moe_r32", (0, 1), (6,), ops, FrozenMapping(ts), chips_hint=chips)


def test_shape_template_run_bytes_reflects_in_slice_width_and_dtype() -> None:
    """DM run_bytes equals min(256, in_slice_width * eb) on width cuts and 256 on row cuts."""
    bf16_ts = TensorSpec(
        0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 32, "Hidden": 2048}), 131_072
    )
    fp8_ts = TensorSpec(
        1, "xf", Space.DM, "fp8", FrozenMapping({"Rows": 32, "Hidden": 2048}), 65_536
    )

    w16_cuts = tuple(width_partition_cuts(bf16_ts))
    w256_cuts = tuple(width_256b_cuts(bf16_ts))
    r_cuts = tuple(row_partition_cuts(bf16_ts))
    assert w16_cuts and w256_cuts and r_cuts

    t_w16 = make_tpl(bf16_ts, Space.DM, w16_cuts)
    t_w256 = make_tpl(bf16_ts, Space.DM, w256_cuts)
    t_row = make_tpl(bf16_ts, Space.DM, r_cuts)
    assert t_w16.run_bytes == 32
    assert t_w256.run_bytes == 256
    assert t_row.run_bytes == 256
    assert make_cut_tpl(bf16_ts, Space.DM, w16_cuts, -1).run_bytes == 32
    assert make_cut_tpl(bf16_ts, Space.DM, w256_cuts, -1).run_bytes == 256
    assert make_cut_tpl(bf16_ts, Space.DM, r_cuts, 0).run_bytes == 256
    assert dm_physical_copies(t_w256) == 1
    assert dm_physical_copies(t_row) == 1

    dims = (("Rows", 32), ("Hidden", 2048))
    assert dm_run_bytes(dims, tuple(regime_cuts(2048, 1, 4, 64)), "bf16") == 8
    assert dm_run_bytes(dims, tuple(regime_cuts(2048, 1, 2, 16)), "bf16") == 64
    assert dm_run_bytes(dims, tuple(regime_cuts(2048, 1, 4, 16)), "bf16") == 32
    w256_reg = tuple(w256_regime_cuts(2048, tuple(regime_cuts(2048, 1, 4, 16)), "bf16"))
    assert w256_reg == w256_cuts
    assert dm_run_bytes(dims, w256_reg, "bf16") == 256

    fp8_w16 = make_tpl(fp8_ts, Space.DM, tuple(width_partition_cuts(fp8_ts)))
    fp8_w256 = make_tpl(fp8_ts, Space.DM, tuple(width_256b_cuts(fp8_ts)))
    assert fp8_w16.run_bytes == 16
    assert fp8_w256.run_bytes == 256
    assert dm_physical_copies(fp8_w256) == 1


def test_translayout_prices_32b_strided_hbm_dm_shatter_vs_256b_contiguous() -> None:
    """32 B strided HBM<->DM costs ~30-45 us per 128 KiB vs <3 us for 256 B-contiguous DM."""
    m = Machine(chips=2)
    nb = 131_072
    dims = (("Rows", 32), ("Hidden", 2048))
    hbm = ShapeTemplate(Space.HBM, "bf16", dims, (), 512, 256, False, nb)
    dm_32b = ShapeTemplate(
        Space.DM,
        "bf16",
        dims,
        (
            AxisCut("Hidden", 2, "cluster"),
            AxisCut("Hidden", 4, "pe"),
            AxisCut("Hidden", 16, "slice"),
        ),
        512,
        32,
        False,
        nb,
    )
    dm_256b_w = ShapeTemplate(
        Space.DM,
        "bf16",
        dims,
        (
            AxisCut("Hidden", 2, "cluster"),
            AxisCut("Hidden", 4, "pe"),
            AxisCut("Hidden", 2, "slice"),
        ),
        512,
        256,
        False,
        nb,
    )
    dm_256b_row = ShapeTemplate(
        Space.DM,
        "bf16",
        dims,
        (AxisCut("Rows", 2, "cluster"), AxisCut("Rows", 8, "slice")),
        512,
        256,
        False,
        nb,
    )

    in_32b = {o.mode: o for o in translayout.options(hbm, dm_32b, m)}["dma_gather"].total_us
    out_32b = {o.mode: o for o in translayout.options(dm_32b, hbm, m)}["dma_store"].total_us
    assert 30.0 <= in_32b <= 45.0, f"expected 32 B HBM->DM in [30, 45] us, got {in_32b}"
    assert 30.0 <= out_32b <= 45.0, f"expected 32 B DM->HBM in [30, 45] us, got {out_32b}"

    for dm_ok in (dm_256b_w, dm_256b_row):
        in_ok = {o.mode: o for o in translayout.options(hbm, dm_ok, m)}["dma_gather"].total_us
        out_ok = {o.mode: o for o in translayout.options(dm_ok, hbm, m)}["dma_store"].total_us
        assert in_ok < 3.0, f"expected 256 B HBM->DM < 3 us, got {in_ok}"
        assert out_ok < 3.0, f"expected 256 B DM->HBM < 3 us, got {out_ok}"

    # Verify monotonicity with stream bandwidth scaling.
    m_slow = replace(m, stream_tbps=0.70)
    in_32b_slow = {o.mode: o for o in translayout.options(hbm, dm_32b, m_slow)}[
        "dma_gather"
    ].total_us
    assert in_32b_slow > in_32b * 1.5


def test_solve_atomic_moe_r32_selects_256b_contiguous_1x_dm() -> None:
    """fos.solve() picks 256 B-contiguous 1x DM (not 32 B Hidden%16) on atomic_moe_r32."""
    m = Machine(chips=2)
    for out_space in (Space.HBM, Space.DM):
        prog = build_hbm_moe_r32(out_space=out_space, chips=2)
        sol = api.solve(prog, api.SearchSpec(machine=m, chips=2))
        assert sol.verdict.verified
        assert sol.lower_bound_us <= sol.upper_bound_us + 1e-6

        pack = populate_all(prog, m, chips=2)
        for op_name in ("router", "experts", "combine_begin", "combine_finish"):
            cand = next(c for c in pack.pruned[op_name] if c.name == sol.chosen[op_name])
            assert cand.in_cuts[0].space == Space.DM
            assert cand.in_cuts[0].run_bytes == 256, (
                f"{op_name} ({cand.name}) selected strided run_bytes={cand.in_cuts[0].run_bytes}"
            )
            assert dm_physical_copies(cand.in_cuts[0]) == 1

        spec = api.parse_schedule_json(sol.schedule_json)
        dm_maps = [mp for mp in spec.mappings if mp.name.startswith("Dm")]
        assert dm_maps
        for mp in dm_maps:
            assert not (mp.cluster == "2" and mp.slice == "256"), f"512x DM emitted: {mp}"
            assert "Hidden % 16" not in mp.in_slice, f"32 B Hidden%16 emitted: {mp}"
            assert "Hidden % 128" in mp.in_slice or "Rows %" in mp.in_slice, (
                f"expected 256 B-contiguous DM mapping, got {mp}"
            )
        convs = [s for s in spec.stmts if isinstance(s, ConvertStmt)]
        dm_to_dm = [c for c in convs if c.from_map.startswith("Dm") and c.to_map.startswith("Dm")]
        assert not dm_to_dm, f"unexpected DM->DM repartition on atomic_moe_r32: {dm_to_dm}"
