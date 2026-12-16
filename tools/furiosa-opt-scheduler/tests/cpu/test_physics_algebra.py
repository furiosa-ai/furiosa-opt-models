"""Unit tests locking steady-state fold, padded DM, switch/store physics, and tiling algebra."""

from __future__ import annotations

from dataclasses import replace

from furiosa_opt_scheduler import cost
from furiosa_opt_scheduler.cost.events import FOLD_THRESHOLD, expand
from furiosa_opt_scheduler.cost.fold import FoldRuntime, LoopFold, SimCursors
from furiosa_opt_scheduler.ir import mapping, visa, work
from furiosa_opt_scheduler.ir import schedule as sc
from furiosa_opt_scheduler.ir.schedule import layout as ly
from furiosa_opt_scheduler.ir.schedule import tile as tile_mod
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine, MemoryContention
from furiosa_opt_scheduler.search import program as pg
from furiosa_opt_scheduler.search.program import footprint as fp
from furiosa_opt_scheduler.search.program import pricing as pr
from furiosa_opt_scheduler.search.program import tiling

ONE = mapping.Broadcast(size=1)
MAIN = work.ComputeUnit.MAIN
SUB = work.ComputeUnit.SUB
FP8 = mapping.Scalar.F8E4M3
BF16 = mapping.Scalar.BF16


def test_fold_clamps_per_engine_delta_and_folds_above_threshold() -> None:
    """Fold threshold is `6` and `FoldRuntime.complete` clamps per-engine deltas to `<= d_max`."""
    assert FOLD_THRESHOLD == 6
    r_op = sc.Run(
        bind="y",
        op="Op",
        named="op_a",
        position=(sc.Index(var="i"),),
        operands=(sc.Operand(name="x"),),
        output="y",
        tu=sc.Tu.MAIN,
    )
    loop = sc.Each(
        axis="Step",
        tile=None,
        count="steps",
        var="i",
        carry="x",
        init="x",
        bind="out",
        result="y",
        body=(r_op,),
    )
    dm_x = ly.DmTensor(
        name="x", scalar=BF16, chip=ONE, cluster=ONE, slice=ONE, element=mapping.Broadcast(size=64)
    )
    dm_y = dm_x.model_copy(update={"name": "y"})
    sched = sc.ScheduleIr(
        family="u::fold_thr",
        chips=1,
        counts=(("Step", "steps", 8),),
        tensors=(dm_x, dm_y),
        body=(loop,),
    )
    v_ir = visa.VisaIr("f", 1, work.Graph((work.Dpe("op_a", 10**7, FP8, MAIN),), ()))
    assert len(expand(sched, v_ir, cost.Shape((("Step", 5),))).folds) == 0
    assert len(expand(sched, v_ir, cost.Shape((("Step", 6),))).folds) == 0
    assert len(expand(sched, v_ir, cost.Shape((("Step", 8),))).folds) == 1

    # Transient alignment jump: Main jumps by 1800 us while loop steady period d_max is 14 us.
    rt = FoldRuntime.of((LoopFold(iter1=(0, 1), iter2=(2, 3), extra_trips=293),))
    cur = SimCursors(dict.fromkeys(work.Engine, Interval.ZERO))
    tdma_it = work.Hbm("ld", 4096, 256, work.HbmDirection.READ, work.Engine.TDMA)
    main_it = work.Ve("ve", 4096, 1, MAIN, inter_slice=True)
    dpe_it = work.Dpe("mm", 4096, FP8, MAIN)
    rt.complete(0, main_it, Interval(Duration(308_700.0), Duration(308_700.0)), cur)
    rt.complete(1, tdma_it, Interval(Duration(310_500.0), Duration(310_500.0)), cur)
    rt.complete(2, tdma_it, Interval(Duration(310_513.5), Duration(310_513.5)), cur)
    rt.complete(3, main_it, Interval(Duration(310_514.0), Duration(310_514.0)), cur)
    # Without clamping, Main/VE/Switch jump by 1814 * 293 = +531.5 ms; clamped max is 14 * 293.
    expected_cap = 310_514.0 + 14.0 * 293
    assert cur.engine_end[work.Engine.MAIN].upper.microseconds <= expected_cap + 1.0
    assert cur.switch_end.upper.microseconds <= expected_cap + 1.0
    assert cur.ve_end.upper.microseconds <= expected_cap + 1.0
    assert cur.total.upper.microseconds <= expected_cap + 1.0

    # DPE jump clamp when DPE appears late in iter2 relative to iter1.
    rt_d = FoldRuntime.of((LoopFold(iter1=(0, 1), iter2=(2, 3), extra_trips=100),))
    cur_d = SimCursors(dict.fromkeys(work.Engine, Interval.ZERO))
    rt_d.complete(0, dpe_it, Interval(Duration(10.0), Duration(10.0)), cur_d)
    rt_d.complete(1, tdma_it, Interval(Duration(100.0), Duration(100.0)), cur_d)
    rt_d.complete(2, tdma_it, Interval(Duration(110.0), Duration(110.0)), cur_d)
    rt_d.complete(3, dpe_it, Interval(Duration(110.0), Duration(110.0)), cur_d)
    assert cur_d.dpe_end.upper.microseconds <= 110.0 + 10.0 * 100 + 1e-6


def test_padded_dm_tensor_reflects_padding_in_allocated_slice_and_ppn() -> None:
    """Padded `17#32` tensors report exact per-slice DM (`165 KiB`) and PPN without `/512` loss."""
    igrp = mapping.Symbol(symbol="InterGrp", size=17)
    hid = mapping.Symbol(symbol="Hidden", size=5120)
    iblk = mapping.Symbol(symbol="InterBlk", size=256)
    sl_pad = mapping.Pair(
        left=mapping.Padding(inner=igrp, padding=32, padding_kind=mapping.PaddingKind.TOP),
        right=mapping.Stride(inner=hid, stride=640),
    )
    wt = ly.DmTensor(
        name="w",
        scalar=FP8,
        chip=mapping.Symbol(symbol="ChipAxis", size=2),
        cluster=mapping.Broadcast(size=2),
        slice=sl_pad,
        element=mapping.Pair(left=iblk, right=mapping.Modulo(inner=hid, modulo=640)),
    )
    wt_sc = ly.DmTensor(
        name="w_scales",
        scalar=mapping.Scalar.F32,
        chip=mapping.Symbol(symbol="ChipAxis", size=2),
        cluster=mapping.Broadcast(size=2),
        slice=sl_pad,
        element=mapping.Pair(
            left=iblk,
            right=mapping.Stride(inner=mapping.Modulo(inner=hid, modulo=640), stride=128),
        ),
    )
    assert wt.slice_size() == 163_840
    assert wt_sc.slice_size() == 5_120
    assert wt.slice_size() + wt_sc.slice_size() == 168_960
    assert wt.per_chip_size() == 44_564_480
    step = fp.TileStep("Tile32", 32, 64)
    assert fp.scaled_slice_dm(wt, {"Row": 64}, 1.0, 0, step) == 163_840

    # Padding on element reflects padding floor AND grows when inner exceeds padding.
    t17 = mapping.Symbol(symbol="Tile17", size=17)
    pad_el = mapping.Padding(inner=t17, padding=32, padding_kind=mapping.PaddingKind.TOP)
    assert pad_el.allocated() == 32
    assert pad_el.allocated({"Tile17": 64}) == 64
    rescaled = pad_el.rescale("Tile17", 17, 64)
    assert rescaled.allocated() == 64
    el_dm = ly.DmTensor(name="e", scalar=FP8, chip=ONE, cluster=ONE, slice=ONE, element=pad_el)
    assert el_dm.slice_size() == 32
    assert fp.scaled_slice_dm(el_dm, {"Tile17": 128}, 1.0, 0, fp.TileStep("Tile17", 17, 17)) == 32

    # Per-slice PPN accounting must reflect 165 KiB/slice (>= 11 subunits = 5.5 PPNs), not 7.
    m, comp = Machine(chips=2), Compiler(enforce_ppn=True)
    hbm_ld = work.Hbm("ld_w", 45_957_120, 256, work.HbmDirection.READ, work.Engine.TDMA)
    v_ir = visa.VisaIr("pad", 2, work.Graph((hbm_ld,), ()), origin_peak_dm={"ld_w": 45_957_120})
    ctx = pr.OpContext(
        "ld_w",
        "ld_w",
        (hbm_ld,),
        (),
        frozenset(),
        True,
        False,
        False,
        True,
        True,
        True,
        False,
        1,
        pg.ResourceId.TDMA,
        v_ir,
        m,
        comp,
    )
    tm = pr.TileMetrics(
        45_957_120,
        45_957_120,
        1.0,
        1.0,
        1,
        1,
        1,
        0,
        0,
        1.0,
        1.0,
        1.0,
        1,
        (44_564_480, 1_392_640),
        slice_tb=168_960,
    )
    sc_cost = pr.price_shape(
        ctx, tm, pr.ChoiceConfig(MemoryContention.UNCONTENDED, work.MemorySpace.DM, False, 1), None
    )
    assert sc_cost.out_slice_dm == 168_960
    assert sc_cost.out_ppn >= 11


def test_switch_engine_ring_scale_and_burst32_small_store_pricing() -> None:
    """`Switch<Main>` runs on `Engine.MAIN` in `<30 us`; `burst=32` small stores stay `<30 us`."""
    m = Machine()
    uncont = MemoryContention.UNCONTENDED

    sw_main = work.Switch("sw_m", 10 << 20, 64, "Transpose", slice_bytes=20_480, unit=MAIN)
    sw_sub = replace(sw_main, origin="sw_s", unit=SUB)
    sw_tdma = work.Switch("sw_t", 65_536, 4, "ClusterSwap")
    assert sw_main.engine is work.Engine.MAIN
    assert sw_sub.engine is work.Engine.SUB
    assert sw_tdma.engine is work.Engine.TDMA

    dur_sw = cost.duration(sw_main, uncont, m)
    assert dur_sw.upper < Duration(30.0)

    ld = work.Hbm("ld", 32 << 20, 256, work.HbmDirection.READ, work.Engine.TDMA)
    spans, total, _ = cost.timeline.simulate(work.Graph((sw_main, ld), ()), m, Interval.ZERO)
    by_orig = {s.origin: s for s in spans}
    assert by_orig["sw_m"].engine is work.Engine.MAIN
    assert by_orig["ld"].engine is work.Engine.TDMA
    dur_ld = cost.duration(ld, uncont, m)
    assert total.midpoint < dur_ld.midpoint + dur_sw.midpoint

    # Full-beat burst=32 small stores stay < 30 us, while sub-beat burst=8 keeps RMW cliff.
    st_512k = work.Hbm("st512", 524_288, 32, work.HbmDirection.WRITE, work.Engine.TDMA)
    st_384k = work.Hbm(
        "st384",
        393_216,
        32,
        work.HbmDirection.WRITE,
        work.Engine.TDMA,
        active_clusters=2,
        active_pes=6,
        active_slices=384,
    )
    st_8b = work.Hbm("st8", 81_920, 8, work.HbmDirection.WRITE, work.Engine.TDMA, active_slices=128)
    assert cost.duration(st_512k, uncont, m).midpoint < Duration(30.0)
    assert cost.duration(st_384k, uncont, m).upper < Duration(30.0)
    assert cost.duration(st_8b, uncont, m).lower > Duration(100.0)


def test_resolve_tile_axis_excludes_chip_axes_and_falls_back_to_each_axis() -> None:
    """Factored tile loops never resolve `ChipAxis` and fall back to `each.axis`."""
    chip_ax = mapping.Symbol(symbol="ChipAxis", size=4)
    qsl8 = mapping.Symbol(symbol="QSl8", size=8)
    qsub32 = mapping.Symbol(symbol="QSub32", size=32)
    qrows = mapping.Symbol(symbol="QSliceRows", size=8)
    head = mapping.Symbol(symbol="Head", size=128)
    dm_q = ly.DmTensor(
        name="q_dm",
        scalar=BF16,
        chip=chip_ax,
        cluster=mapping.Broadcast(size=2),
        slice=mapping.Pair(left=qsl8, right=qsub32),
        element=mapping.Pair(left=qrows, right=head),
    )
    run_q = sc.Run(
        bind="q_dm",
        op="Score",
        named="score_0",
        position=(sc.Index(var="q"),),
        operands=(sc.Operand(name="inp"),),
        output="q_dm",
        axes=(("QueryTile", sc.IteratorKind.PARALLEL),),
        tu=sc.Tu.MAIN,
    )
    each_2048 = sc.Each(
        axis="QueryTile", tile=2048, count="queries", var="q", carry="()", body=(run_q,)
    )
    assert tile_mod.resolve_tile_axis(each_2048, {"q_dm": dm_q}) == "QueryTile"

    # Even when tile == 4 matches ChipAxis size 4, ChipAxis is excluded.
    each_4 = sc.Each(axis="QueryTile", tile=4, count="queries", var="q", carry="()", body=(run_q,))
    assert tile_mod.resolve_tile_axis(each_4, {"q_dm": dm_q}) == "QueryTile"


def test_tile_candidates_allows_polymorphic_ops_and_rejects_opaque_fixed_ops() -> None:
    """Polymorphic generic ops unlock bidirectional tiling; opaque fixed-extent ops stay pinned."""
    t32 = mapping.Symbol(symbol="Tile32", size=32)
    hid = mapping.Symbol(symbol="Hidden", size=512)
    cap = mapping.Symbol(symbol="RowCap", size=256)
    dm_row = ly.DmTensor(
        name="x",
        scalar=BF16,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=mapping.Pair(left=t32, right=hid),
    )
    vrf_wt = ly.VrfTensor(
        name="ws",
        scalar=mapping.Scalar.F32,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=mapping.Broadcast(size=64),
    )
    wt_dm = ly.DmTensor(
        name="w",
        scalar=FP8,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=mapping.Broadcast(size=256),
    )
    hbm_out = ly.HbmTensor(
        name="out", scalar=BF16, chip=ONE, element=mapping.Pair(left=cap, right=hid)
    )
    pos = (sc.Index(var="t"),)
    ar = (("Row", sc.IteratorKind.PARALLEL),)
    body = (
        sc.Run(
            bind="x1",
            op="Normalize",
            named="norm_1",
            position=pos,
            operands=(sc.Operand(name="x"),),
            output="x1",
            type_args=("Hidden",),
            axes=ar,
            tu=sc.Tu.MAIN,
        ),
        sc.Run(
            bind="ws",
            op="Transfer",
            named="xfer_ws",
            position=pos,
            operands=(sc.Operand(name="w"),),
            output="ws",
            axes=ar,
            tu=sc.Tu.SUB,
        ),
        sc.Run(
            bind="x2",
            op="SwiGlu",
            named="swiglu_2",
            position=pos,
            operands=(sc.Operand(name="x1"),),
            output="x2",
            axes=ar,
            tu=sc.Tu.MAIN,
        ),
        sc.Run(
            bind="x3",
            op="Add",
            named="add_3",
            position=pos,
            operands=(sc.Operand(name="x2"), sc.Operand(name="x1")),
            output="x3",
            axes=ar,
            tu=sc.Tu.MAIN,
        ),
        sc.Run(
            bind="out",
            op="Transfer",
            named="store_4",
            position=pos,
            operands=(sc.Operand(name="x3"),),
            output="out",
            axes=ar,
            dma=sc.Dma.TENSOR,
        ),
    )
    layouts: dict[str, ly.Tensor] = {
        "x": dm_row,
        "x1": dm_row.model_copy(update={"name": "x1"}),
        "x2": dm_row.model_copy(update={"name": "x2"}),
        "x3": dm_row.model_copy(update={"name": "x3"}),
        "w": wt_dm,
        "ws": vrf_wt,
        "out": hbm_out,
    }
    each_poly = sc.Each(axis="Row", tile=32, count="rows", var="t", carry="()", body=body)
    env = pg.Envelope((("Row", range(1, 257)),))
    cands = tiling.tile_candidates(each_poly, env, 1, 8, layouts)
    assert cands == (8, 16, 32, 64, 128, 256)

    # Opaque fixed-extent ops (Cols=4096 != tile 512) must NOT rescale.
    cols = mapping.Symbol(symbol="Cols", size=4096)
    w_fix = ly.DmTensor(
        name="w_fix",
        scalar=FP8,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=mapping.Pair(left=cols, right=mapping.Broadcast(size=8)),
    )
    r_fix = sc.Run(
        bind="w_fix",
        op="LoadWt",
        named="lw",
        position=(sc.Index(var="c"),),
        operands=(),
        output="w_fix",
        axes=(("Cols", sc.IteratorKind.PARALLEL),),
        dma=sc.Dma.TENSOR,
    )
    each_fix = sc.Each(axis="Cols", tile=512, count="cols", var="c", carry="()", body=(r_fix,))
    env_fix = pg.Envelope((("Cols", range(4096, 4097)),))
    assert tiling.tile_candidates(each_fix, env_fix, 1, 8, {"w_fix": w_fix}) == (512,)
