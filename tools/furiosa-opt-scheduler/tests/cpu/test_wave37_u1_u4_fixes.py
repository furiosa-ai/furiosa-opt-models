"""RED->GREEN verification for Wave 37 U1..U4 silicon-proven scheduler fixes."""

from __future__ import annotations

from furiosa_opt_scheduler import api
from furiosa_opt_scheduler.cost.timeline import TimelineStep, simulate_timeline
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.emit_types import EmitOptions
from furiosa_opt_scheduler.search.codegen.method_emit import op_transfer
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    BeginStmt,
    ConvertStmt,
    RunStmt,
    ScheduleMapping,
    build_schedule_ir,
    resolve_transfer,
)
from furiosa_opt_scheduler.search.space.cuts import Step, make_candidate
from furiosa_opt_scheduler.search.space.dm_layout import (
    VRF_BANK_BYTES,
    dm_physical_bytes,
    dm_physical_copies,
    norm_dm_vrf_bytes,
    norm_in_slice_dims,
)
from furiosa_opt_scheduler.search.space.ops import populate_all


def build_dm_block_prog(rows: int = 16, width: int = 1024, *, chips: int = 2) -> Program:
    nb = rows * width * 2
    axes = FrozenMapping({"DmRows": rows, "LocalHidden": width})
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", axes, nb),
        1: TensorSpec(1, "norm1", Space.DM, "bf16", axes, nb),
        2: TensorSpec(2, "act1", Space.DM, "bf16", axes, nb),
        3: TensorSpec(3, "peer", Space.DM, "bf16", axes, nb),
        4: TensorSpec(4, "norm2", Space.DM, "bf16", axes, nb),
        5: TensorSpec(5, "act2", Space.DM, "bf16", axes, nb),
        6: TensorSpec(6, "combined", Space.DM, "bf16", axes, nb),
        7: TensorSpec(7, "out", Space.DM, "bf16", axes, nb),
    }
    ops = (
        Op("norm1", "norm", OpRole.NORM, (0,), (1,)),
        Op("act1", "silu", OpRole.ACT, (1,), (2,)),
        Op(
            "combine_begin",
            "expert_combine",
            OpRole.PCIE,
            (2,),
            (3,),
            attrs=FrozenMapping(
                {
                    "live_rows": rows,
                    "hidden": width,
                    "moe_leaf": "combine",
                    "phase": "begin",
                    "pair_with": "combine",
                }
            ),
        ),
        Op("norm2", "norm", OpRole.NORM, (1,), (4,)),
        Op("act2", "silu", OpRole.ACT, (4,), (5,)),
        Op(
            "combine_finish",
            "add_peer",
            OpRole.ADD,
            (2, 3),
            (6,),
            attrs=FrozenMapping({"phase": "finish", "pair_with": "combine"}),
        ),
        Op("add_res", "add", OpRole.ADD, (6, 5), (7,)),
    )
    return Program("dm_block", (0,), (7,), ops, FrozenMapping(ts), chips_hint=chips)


def build_split_moe_prog(rows: int, *, chips: int = 2, hidden: int = 2048) -> Program:
    experts, inter, top_k = 256, 512, 8
    act_nb, rt_nb = rows * hidden * 2, rows * top_k * 4
    w_nb = experts * hidden * inter * 3 // max(1, chips)
    sh = ContractionShape(rows, hidden, inter, groups=experts, fp8=True)
    ts = {
        0: TensorSpec(
            0, "norm_dm", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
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
            6, "combined", Space.DM, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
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
    return Program(f"atomic_moe_r{rows}", (0, 1), (6,), ops, FrozenMapping(ts), chips_hint=chips)


def test_u1_physical_dm_bytes_and_partitioned_combine_reject_512x_replication() -> None:
    """Uncut DM carries 512x bytes; partitioned DM combine eliminates 512x PCIe/repartition."""
    m = Machine(chips=2)
    uncut = ShapeTemplate(
        Space.DM, "bf16", (("Rows", 32), ("Hidden", 2048)), (), 512, 256, False, 131_072
    )
    part = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 32), ("Hidden", 2048)),
        (
            AxisCut("Hidden", 2, "cluster"),
            AxisCut("Hidden", 4, "pe"),
            AxisCut("Hidden", 16, "slice"),
        ),
        512,
        256,
        False,
        131_072,
    )
    assert dm_physical_copies(uncut) == 512
    assert dm_physical_bytes(uncut, 131_072) == 512 * 131_072
    assert dm_physical_copies(part) == 1
    assert dm_physical_bytes(part, 131_072) == 131_072

    # Timeline enforces physical peer TDMA wire-byte floor on chip_shuffle steps.
    tl_bad = simulate_timeline(
        (TimelineStep("tdma_chip_shuffle_half", Engine.COLLECTIVE, 6.0, pcie_bytes=512 * 131_072),),
        m,
    )
    tl_good = simulate_timeline(
        (TimelineStep("tdma_chip_shuffle_half", Engine.COLLECTIVE, 6.0, pcie_bytes=131_072),), m
    )
    assert tl_bad.makespan_us > 1_800.0
    assert tl_good.makespan_us < 20.0

    # DM block (16x1024) selects 1x row-partitioned DM with zero repartitions and zero 512x maps.
    sol_blk = api.solve(build_dm_block_prog(16, 1024, chips=2), api.SearchSpec(machine=m, chips=2))
    assert sol_blk.verdict.verified
    spec_blk = api.parse_schedule_json(sol_blk.schedule_json)
    dm_maps = [mp for mp in spec_blk.mappings if mp.name.startswith("Dm")]
    assert dm_maps
    for mp in dm_maps:
        assert not (mp.cluster == "2" and mp.slice == "256"), f"replicated 512x DM emitted: {mp}"
    convs_blk = [s for s in spec_blk.stmts if isinstance(s, ConvertStmt)]
    assert all(c.from_map.startswith("Hbm") for c in convs_blk), (
        f"unexpected DM repartition: {convs_blk}"
    )

    # Split atomic MoE at R=32 matches experts WAVE_R64 directly into combine with zero repartition.
    sol_r32 = api.solve(build_split_moe_prog(32, chips=2), api.SearchSpec(machine=m, chips=2))
    assert sol_r32.verdict.verified
    spec_r32 = api.parse_schedule_json(sol_r32.schedule_json)
    dm_maps_r32 = [mp for mp in spec_r32.mappings if mp.name.startswith("Dm")]
    assert dm_maps_r32
    for mp in dm_maps_r32:
        assert not (mp.cluster == "2" and mp.slice == "256"), f"replicated 512x DM emitted: {mp}"
    convs_r32 = [s for s in spec_r32.stmts if isinstance(s, ConvertStmt)]
    dm_to_dm_r32 = [
        c for c in convs_r32 if c.from_map.startswith("Dm") and c.to_map.startswith("Dm")
    ]
    assert not dm_to_dm_r32, f"expected 0 DM->DM repartitions at R=32, got {dm_to_dm_r32}"


def test_u2_tdma_collective_never_forces_pdma_and_begin_finish_reuses_convert() -> None:
    """TDMA collectives never force Pdma converts, and Begin/Finish deduplicates repartition."""
    m = Machine(chips=2)

    # 1. DM block combine_begin (ctx=Tdma) emits 0 Transfer::Pdma converts.
    sol_blk = api.solve(build_dm_block_prog(16, 1024, chips=2), api.SearchSpec(machine=m, chips=2))
    spec_blk = api.parse_schedule_json(sol_blk.schedule_json)
    convs_blk = [s for s in spec_blk.stmts if isinstance(s, ConvertStmt)]
    assert not any(c.transfer == "Pdma" for c in convs_blk)

    # 2. Split MoE at R=1 (SLICE_R1 Hidden%4 -> combine Hidden%16) emits AT MOST ONE repartition
    #    on experts and reuses the converted variable on Finish (no duplicate combine_in0_2).
    for lift in (False, True):
        prog_r1 = build_split_moe_prog(1, chips=2)
        sol_r1 = api.solve(prog_r1, api.SearchSpec(machine=m, chips=2))
        pack_r1 = populate_all(prog_r1, m, chips=2)
        spec_r1 = build_schedule_ir(
            prog_r1,
            sol_r1.chosen,
            pack_r1.pruned,
            op_order=sol_r1.certificate.op_order,
            edge_bridges=sol_r1.certificate.edge_bridges,
            chips=2,
            opts=EmitOptions(module_lift=lift),
        )
        convs = [s for s in spec_r1.stmts if isinstance(s, ConvertStmt)]
        dm_convs = [c for c in convs if c.from_map.startswith("Dm") and c.to_map.startswith("Dm")]
        assert len(dm_convs) == 1, (
            f"lift={lift}: expected 1 deduplicated DM convert, got {dm_convs}"
        )
        assert dm_convs[0].transfer != "Pdma"
        begins = [s for s in spec_r1.stmts if isinstance(s, BeginStmt)]
        fin = next(s for s in spec_r1.stmts if isinstance(s, RunStmt) and s.path == "combine")
        assert len(begins) == 1
        assert begins[0].args == [f"&{dm_convs[0].bind}"]
        assert any(a.lstrip("&") == dm_convs[0].bind for a in fin.args)

    # 3. TDMA OpRole.PCIE converting DM -> HBM must emit Transfer::Tdma, never Transfer::Pdma.
    dm_t = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 32), ("Hidden", 2048)),
        (AxisCut("Hidden", 2, "cluster"), AxisCut("Hidden", 64, "slice")),
        512,
        256,
        False,
        131_072,
    )
    hbm_t = ShapeTemplate(
        Space.HBM, "bf16", (("Rows", 32), ("Hidden", 2048)), (), 512, 256, False, 131_072
    )
    ts = {
        0: TensorSpec(
            0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 32, "Hidden": 2048}), 131_072
        ),
        1: TensorSpec(
            1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 32, "Hidden": 2048}), 131_072
        ),
    }
    op_p = Op("comm", "pcie", OpRole.PCIE, (0,), (1,), attrs=FrozenMapping({"transfer": "Tdma"}))
    doms_p = {
        "comm": (
            make_candidate(
                "comm_tdma",
                op_p,
                (hbm_t,),
                (hbm_t,),
                (Step("tdma_chip_shuffle", Engine.COLLECTIVE, 8.0, (), (0,), 131_072),),
            ),
        )
    }
    # Force external input 0 into DM via a producer op so comm receives DM -> HBM convert.
    op_src = Op("src", "ve", OpRole.VE, (0,), (2,))
    ts_ext = {
        **ts,
        0: TensorSpec(
            0, "x_in", Space.HBM, "bf16", FrozenMapping({"Rows": 32, "Hidden": 2048}), 131_072
        ),
        2: TensorSpec(
            2, "x_dm", Space.DM, "bf16", FrozenMapping({"Rows": 32, "Hidden": 2048}), 131_072
        ),
    }
    op_p2 = Op("comm", "pcie", OpRole.PCIE, (2,), (1,), attrs=FrozenMapping({"transfer": "Tdma"}))
    prog_p2 = Program(
        "tdma_to_hbm", (0,), (1,), (op_src, op_p2), FrozenMapping(ts_ext), chips_hint=2
    )
    doms_p2 = {
        "src": (
            make_candidate(
                "src_dm", op_src, (hbm_t,), (dm_t,), (Step("ve_main", Engine.MAIN, 1.0),)
            ),
        ),
        "comm": (doms_p["comm"][0],),
    }
    spec_p2 = build_schedule_ir(
        prog_p2,
        {"src": "src_dm", "comm": "comm_tdma"},
        doms_p2,
        chips=2,
        opts=EmitOptions(module_lift=False),
    )
    to_hbm_convs = [
        c for c in spec_p2.stmts if isinstance(c, ConvertStmt) and c.to_map.startswith("Hbm")
    ]
    assert len(to_hbm_convs) == 1
    assert to_hbm_convs[0].transfer == "Tdma"


def test_u3_resolve_transfer_enforces_switch_cluster_and_slice_match() -> None:
    """DM->DM returns Switch iff Cluster and Slice counts match (is_legal_switch), else Tdma."""
    m_cl2_sl256 = ScheduleMapping(
        name="DmRowsHiddenCl2Sl256Ha00001",
        sequence="1",
        chip="2",
        cluster="Hidden / 1024",
        slice="Hidden % 1024 / 4",
        in_slice="Rows, Hidden % 4",
    )
    m_cl2_sl64_pad256 = ScheduleMapping(
        name="DmRowsHiddenCl2Sl64Hb00002",
        sequence="1",
        chip="2",
        cluster="Hidden / 1024",
        slice="Hidden % 1024 / 16 # 256",
        in_slice="Rows, Hidden % 16",
    )
    m_cl2_sl8 = ScheduleMapping(
        name="DmRowsHiddenCl2Sl8Hc00003",
        sequence="1",
        chip="2",
        cluster="2",
        slice="8",
        in_slice="Rows, Hidden",
    )
    m_cl1_sl256 = ScheduleMapping(
        name="DmRowsHiddenCl1Sl256Hd00004",
        sequence="1",
        chip="2",
        cluster="1",
        slice="256",
        in_slice="Rows, Hidden",
    )
    assert resolve_transfer(None, m_cl2_sl256, m_cl2_sl64_pad256) == "Switch"
    assert resolve_transfer("switch_main", m_cl2_sl256, m_cl2_sl64_pad256) == "Switch"
    assert resolve_transfer(None, m_cl2_sl8, m_cl2_sl256) == "Tdma"
    assert resolve_transfer("switch_main", m_cl2_sl8, m_cl2_sl256) == "Tdma"
    assert resolve_transfer(None, m_cl2_sl256, m_cl1_sl256) == "Tdma"
    assert resolve_transfer("switch_main", m_cl2_sl256, m_cl1_sl256) == "Tdma"
    assert resolve_transfer("hbm_repack", m_cl2_sl256, m_cl2_sl64_pad256) == "Tdma"


def test_u4_norm_keeps_noop_transfer_and_enforces_8kib_vrf_guard() -> None:
    """OpRole.NORM always emits Transfer::Noop and rejects unsplit DM widths exceeding 8 KiB VRF."""
    m = Machine(chips=2)

    # 1. op_transfer never emits Transfer::Switch on OpRole.NORM even with switch_active=True.
    op_n = Op("norm1", "norm", OpRole.NORM, (0,), (1,))
    tpl_ok = ShapeTemplate(Space.DM, "bf16", (("Rows", 16), ("LocalHidden", 1024)), (), 512)
    cand_sub = make_candidate(
        "norm_sub_dm",
        op_n,
        (tpl_ok,),
        (tpl_ok,),
        (Step("ve_sub", Engine.SUB, 2.0, switch_active=True),),
    )
    assert op_transfer(op_n, cand_sub, "Sub") == "Noop"

    # 2. Width=2048: zero unsplit-width DM norm candidates (4*2048 + 32*16 = 8,704 > 8,192 B).
    p2048 = build_dm_block_prog(16, 2048, chips=2)
    pack2048 = populate_all(p2048, m, chips=2)
    for c in pack2048.raw["norm1"]:
        if c.in_cuts and c.in_cuts[0].space == Space.DM:
            dims = norm_in_slice_dims(c.in_cuts[0], c.tile_rows)
            assert not dims.width_unsplit, f"illegal unsplit Width=2048 DM norm emitted: {c.name}"
            assert norm_dm_vrf_bytes(c.in_cuts[0], c.tile_rows) <= VRF_BANK_BYTES

    # 3. Width=1024: unsplit-width row-partitioned DM norm fits (4*1024 + 32*2 = 4,160 <= 8,192 B).
    p1024 = build_dm_block_prog(16, 1024, chips=2)
    pack1024 = populate_all(p1024, m, chips=2)
    row_c = next(c for c in pack1024.raw["norm1"] if c.name == "norm_dm_row")
    assert norm_in_slice_dims(row_c.in_cuts[0], row_c.tile_rows).width_unsplit
    assert norm_dm_vrf_bytes(row_c.in_cuts[0], row_c.tile_rows) == 4_160 <= VRF_BANK_BYTES

    # 4. Non-splittable Width=2050: falls back strictly to HBM norm (0 DM norm candidates).
    p2050 = build_dm_block_prog(16, 2050, chips=2)
    pack2050 = populate_all(p2050, m, chips=2)
    assert not any(c.in_cuts and c.in_cuts[0].space == Space.DM for c in pack2050.raw["norm1"])
    assert any(c.name == "norm_hbm" for c in pack2050.raw["norm1"])
