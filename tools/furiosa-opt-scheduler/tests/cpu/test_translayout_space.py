"""Unit and integration tests for Axis 2 (Space/Translayout) and Axis 3 (Transfer Route)."""

from __future__ import annotations

from furiosa_opt_scheduler.ir import visa, work
from furiosa_opt_scheduler.ir.mapping import (
    Broadcast,
    Modulo,
    Padding,
    PaddingKind,
    Pair,
    Scalar,
    Stride,
    Symbol,
)
from furiosa_opt_scheduler.ir.schedule import (
    At,
    DirectMethod,
    Operand,
    Run,
    ScheduleIr,
    TdmaMethod,
)
from furiosa_opt_scheduler.ir.schedule import layout as ly
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.search import program as pg
from furiosa_opt_scheduler.search.program import spacetime
from furiosa_opt_scheduler.search.program.model import Envelope
from furiosa_opt_scheduler.search.space import layout_space, switch
from furiosa_opt_scheduler.search.space.transfer import TransferKind

ONE = Broadcast(size=1)
BF16 = Scalar.BF16
FP8 = Scalar.F8E4M3
F32 = Scalar.F32
MAIN = work.ComputeUnit.MAIN


def test_switch_route_parity_with_rust_route_rs() -> None:
    """`switch.configs` matches Rust `route.rs` across all 7 topologies and padded Broadcast1."""
    m = Machine()
    sizes = {
        "Hidden": 4096,
        "QWidth": 4096,
        "Cap": 512,
        "OutGroups": 8,
        "Intermediate": 12288,
        "RowTile": 64,
        "A": 16,
        "B": 16,
        "C": 256,
        "D": 64,
        "T": 8,
    }
    a, b, c, d, t = (
        Symbol(symbol="A", size=16),
        Symbol(symbol="B", size=16),
        Symbol(symbol="C", size=256),
        Symbol(symbol="D", size=64),
        Symbol(symbol="T", size=8),
    )
    hid = Symbol(symbol="Hidden", size=4096)
    row = Symbol(symbol="RowTile", size=64)
    inter = Symbol(symbol="Intermediate", size=12288)
    og = Symbol(symbol="OutGroups", size=8)

    fwd = switch.configs(switch.SliceDelta(c, t, c, t), sizes, m)
    assert any(isinstance(cfg, ly.Forwarding) for cfg, _ in fwd)

    # Factorized Transpose: [C] -> [C/64, C%2, C/2%32]
    tr_dst = Pair(
        left=Stride(inner=c, stride=64),
        right=Pair(
            left=Modulo(inner=c, modulo=2),
            right=Modulo(inner=Stride(inner=c, stride=2), modulo=32),
        ),
    )
    tr = switch.configs(switch.SliceDelta(c, t, tr_dst, t), sizes, m)
    assert any(cfg == ly.Transpose(slice1=32, slice0=2) for cfg, _ in tr)

    # Broadcast1 into padded slice: [Hidden/16] -> [Hidden/128, 1#8]
    pad8 = Padding(inner=ONE, padding=8, padding_kind=PaddingKind.TOP)
    b1_pad = switch.configs(
        switch.SliceDelta(
            Stride(inner=hid, stride=16),
            Pair(left=row, right=Modulo(inner=hid, modulo=16)),
            Pair(left=Stride(inner=hid, stride=128), right=pad8),
            Pair(left=row, right=Modulo(inner=hid, modulo=128)),
        ),
        sizes,
        m,
    )
    assert any(cfg == ly.Broadcast1(slice1=8, slice0=1) for cfg, _ in b1_pad)

    # Broadcast1 preserving outer padding: [OutGroups, I%768/384, 1#2, I%128/16] -> [..., 1#2, 1#8]
    pad2 = Padding(inner=ONE, padding=2, padding_kind=PaddingKind.TOP)
    outer_i = Pair(left=og, right=Stride(inner=Modulo(inner=inter, modulo=768), stride=384))
    b1_multi = switch.configs(
        switch.SliceDelta(
            Pair(
                left=Pair(left=outer_i, right=pad2),
                right=Stride(inner=Modulo(inner=inter, modulo=128), stride=16),
            ),
            Pair(
                left=row,
                right=Pair(
                    left=Stride(inner=Modulo(inner=inter, modulo=384), stride=128),
                    right=Modulo(inner=inter, modulo=16),
                ),
            ),
            Pair(left=Pair(left=outer_i, right=pad2), right=pad8),
            Pair(left=row, right=Modulo(inner=inter, modulo=384)),
        ),
        sizes,
        m,
    )
    assert any(cfg == ly.Broadcast1(slice1=8, slice0=1) for cfg, _ in b1_multi)

    # Small-ring Padding-slice CustomBroadcast (in_time == out_time): [H/128, 1#8] -> [H/128, 8]
    elem = Pair(left=row, right=Modulo(inner=hid, modulo=128))
    cb_small = switch.configs(
        switch.SliceDelta(
            Pair(left=Stride(inner=hid, stride=128), right=pad8),
            elem,
            Pair(left=Stride(inner=hid, stride=128), right=Broadcast(size=8)),
            elem,
        ),
        sizes,
        m,
    )
    assert any(cfg == ly.CustomBroadcast(ring_size=8) and ring == 8 for cfg, ring in cb_small)

    # Multi-factor non-regular slice permutation CustomBroadcast: [A, B] -> [B%4, B/4, A%4, A/4]
    perm_dst = Pair(
        left=Pair(left=Modulo(inner=b, modulo=4), right=Stride(inner=b, stride=4)),
        right=Pair(left=Modulo(inner=a, modulo=4), right=Stride(inner=a, stride=4)),
    )
    cb_perm = switch.configs(switch.SliceDelta(Pair(left=a, right=b), t, perm_dst, t), sizes, m)
    assert any(cfg == ly.CustomBroadcast(ring_size=256) for cfg, _ in cb_perm)

    # Broadcast01 from route.rs: [C], [T] -> [C/4, D%4], [T/2, C/2%2, T%2, C%2]
    b01_dst_sl = Pair(left=Stride(inner=c, stride=4), right=Modulo(inner=d, modulo=4))
    b01_dst_el = Pair(
        left=Pair(
            left=Stride(inner=t, stride=2),
            right=Modulo(inner=Stride(inner=c, stride=2), modulo=2),
        ),
        right=Pair(left=Modulo(inner=t, modulo=2), right=Modulo(inner=c, modulo=2)),
    )
    b01 = switch.configs(switch.SliceDelta(c, t, b01_dst_sl, b01_dst_el), sizes, m)
    assert any(cfg == ly.Broadcast01(slice1=2, slice0=2, time0=2) for cfg, _ in b01)


def test_scaled_dm_transfer_realizations_and_flit_gate() -> None:
    """`transfer_realizations` handles Scaled (`_scale`/`_scales`) transfers with 64B flit gate."""
    m = Machine()
    sizes = {"Hidden": 4096, "RowTile": 64}
    hid = Symbol(symbol="Hidden", size=4096)
    row = Symbol(symbol="RowTile", size=64)
    cl2 = Broadcast(size=2)
    pad8 = Padding(inner=ONE, padding=8, padding_kind=PaddingKind.TOP)
    src_sl = Pair(left=Stride(inner=hid, stride=128), right=pad8)
    dst_sl = Pair(left=Stride(inner=hid, stride=128), right=Broadcast(size=8))
    code_el = Pair(left=row, right=Modulo(inner=hid, modulo=128))
    sc_el = Pair(left=Stride(inner=Modulo(inner=hid, modulo=128), stride=128), right=row)

    src_c = ly.DmTensor(name="qi", scalar=FP8, chip=ONE, cluster=cl2, slice=src_sl, element=code_el)
    src_s = ly.DmTensor(
        name="qi_scale", scalar=F32, chip=ONE, cluster=cl2, slice=src_sl, element=sc_el
    )
    dst_c = ly.DmTensor(name="qo", scalar=FP8, chip=ONE, cluster=cl2, slice=dst_sl, element=code_el)
    dst_s = ly.DmTensor(
        name="qo_scale", scalar=F32, chip=ONE, cluster=cl2, slice=dst_sl, element=sc_el
    )
    run = Run(
        bind="qo",
        op="Transfer",
        named="op:10",
        position=(At(step=0),),
        operands=(Operand(name="qi"),),
        output="qo",
        exec_method=TdmaMethod(),
    )
    layouts = {"qi": src_c, "qi_scale": src_s, "qo": dst_c, "qo_scale": dst_s}
    reals = spacetime.transfer_realizations(run, layouts, [sizes], m)
    kinds = {r[0].transfers[0].kind for r in reals}
    assert TransferKind.SWITCH in kinds and TransferKind.HBM_MULTICAST in kinds
    sw_r = next(r[0] for r in reals if r[0].transfers[0].kind is TransferKind.SWITCH)
    assert sw_r.transfers[0].switch == ly.CustomBroadcast(ring_size=8)
    assert sum(1 for it in sw_r.transfers[0].items if isinstance(it, work.Switch)) == 2

    # Unaligned 32B scale (RowTile=8, f32 -> 32B not divisible by 64B flit) must reject Switch.
    bad_sizes = {"Hidden": 4096, "RowTile": 8}
    bad_row = Symbol(symbol="RowTile", size=8)
    bad_el = Pair(left=bad_row, right=Modulo(inner=hid, modulo=128))
    bad_sc_el = Pair(left=Stride(inner=Modulo(inner=hid, modulo=128), stride=128), right=bad_row)
    bad_layouts = {
        "qi": src_c.model_copy(update={"element": bad_el}),
        "qi_scale": src_s.model_copy(update={"element": bad_sc_el}),
        "qo": dst_c.model_copy(update={"element": bad_el}),
        "qo_scale": dst_s.model_copy(update={"element": bad_sc_el}),
    }
    bad_reals = spacetime.transfer_realizations(run, bad_layouts, [bad_sizes], m)
    assert not any(r[0].transfers[0].kind is TransferKind.SWITCH for r in bad_reals)


def test_contraction_realizations_unlocks_trf_pipelines_with_32kib_gate() -> None:
    """`contraction_realizations` unlocks ClusterSharding & TrfOperand on TrfTensor operands."""
    m = Machine()
    sizes = {
        "RowTile": 64,
        "Hidden": 4096,
        "QWidth": 4096,
        "OutGroups": 8,
        "Head": 128,
        "Intermediate": 12288,
    }
    row = Symbol(symbol="RowTile", size=64)
    hid = Symbol(symbol="Hidden", size=4096)
    qw = Symbol(symbol="QWidth", size=4096)
    og = Symbol(symbol="OutGroups", size=8)
    head = Symbol(symbol="Head", size=128)
    inter = Symbol(symbol="Intermediate", size=12288)
    cl2 = Broadcast(size=2)

    # Act in Trf (8 KiB) + Weight in Dm (32 KiB) -> all 4 (ClusterSharding, TrfOperand) modes legal.
    act_trf = ly.TrfTensor(
        name="a_trf",
        scalar=FP8,
        chip=ONE,
        cluster=cl2,
        slice=Pair(left=og, right=Stride(inner=hid, stride=128)),
        lane=Modulo(inner=row, modulo=8),
        element=Pair(left=Stride(inner=row, stride=8), right=Modulo(inner=hid, modulo=128)),
    )
    wt_32k = ly.DmTensor(
        name="w_dm",
        scalar=FP8,
        chip=ONE,
        cluster=Stride(inner=qw, stride=2048),
        slice=Pair(
            left=Stride(inner=Modulo(inner=qw, modulo=2048), stride=256),
            right=Stride(inner=hid, stride=128),
        ),
        element=Pair(
            left=Stride(inner=Modulo(inner=qw, modulo=256), stride=128),
            right=Pair(left=head, right=Modulo(inner=hid, modulo=128)),
        ),
    )
    out_dm = ly.DmTensor(
        name="y_dm",
        scalar=BF16,
        chip=ONE,
        cluster=cl2,
        slice=Pair(
            left=Pair(left=og, right=Stride(inner=Modulo(inner=qw, modulo=256), stride=128)),
            right=Padding(
                inner=Stride(inner=row, stride=8), padding=16, padding_kind=PaddingKind.TOP
            ),
        ),
        element=Pair(left=Modulo(inner=row, modulo=8), right=head),
    )
    run = Run(
        bind="y_dm",
        op="Contract",
        named="op:13",
        position=(At(step=0),),
        operands=(Operand(name="a_trf"), Operand(name="w_dm")),
        output="y_dm",
        exec_method=DirectMethod(tu=MAIN),
    )
    reals = spacetime.contraction_realizations(
        run, {"a_trf": act_trf, "w_dm": wt_32k, "y_dm": out_dm}, [sizes], m, True
    )
    modes = {(r[0].cluster, r[0].trf_operand) for r in reals}
    assert modes == {
        (spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.ACTIVATION),
        (spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.WEIGHT),
        (spacetime.ClusterSharding.REDUCE_CLUSTER, spacetime.TrfOperand.ACTIVATION),
        (spacetime.ClusterSharding.REDUCE_CLUSTER, spacetime.TrfOperand.WEIGHT),
    }
    assert all(r[0].trf_slice_bytes <= 32 * 1024 for r in reals)
    assert any(r[0].input_layouts for r in reals)

    # Large Weight (96 KiB > 32 KiB TRF half-bank) must reject TrfOperand.WEIGHT.
    wt_96k = ly.DmTensor(
        name="w_big",
        scalar=FP8,
        chip=ONE,
        cluster=Stride(inner=inter, stride=6144),
        slice=Pair(
            left=Stride(inner=Modulo(inner=inter, modulo=6144), stride=768),
            right=Stride(inner=hid, stride=128),
        ),
        element=Pair(left=Modulo(inner=inter, modulo=768), right=Modulo(inner=hid, modulo=128)),
    )
    out_big = ly.DmTensor(
        name="y_big",
        scalar=BF16,
        chip=ONE,
        cluster=cl2,
        slice=Pair(left=og, right=Stride(inner=Modulo(inner=inter, modulo=768), stride=24)),
        element=Pair(left=row, right=Modulo(inner=inter, modulo=24)),
    )
    run_big = run.model_copy(
        update={
            "bind": "y_big",
            "output": "y_big",
            "operands": (Operand(name="a_trf"), Operand(name="w_big")),
        }
    )
    reals_big = spacetime.contraction_realizations(
        run_big, {"a_trf": act_trf, "w_big": wt_96k, "y_big": out_big}, [sizes], m, True
    )
    big_modes = {(r[0].cluster, r[0].trf_operand) for r in reals_big}
    assert big_modes == {
        (spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.ACTIVATION),
        (spacetime.ClusterSharding.REDUCE_CLUSTER, spacetime.TrfOperand.ACTIVATION),
    }


def test_compute_slice_plans_expands_padded_dm_compute_and_prices_ve_speedup() -> None:
    """`compute_slice_plans` expands `Padding(1, P)` and idle slices with flit + VRF checks."""
    m = Machine()
    sizes = {"Hidden": 4096, "RowTile": 64}
    hid = Symbol(symbol="Hidden", size=4096)
    row = Symbol(symbol="RowTile", size=64)
    cl2 = Broadcast(size=2)
    pad8 = Padding(inner=ONE, padding=8, padding_kind=PaddingKind.TOP)
    sl_pad = Pair(left=Stride(inner=hid, stride=128), right=pad8)

    # Quantize with `_scale`: k=2 (128B) and k=4 (64B) pass; k=8 (32B) rejected by 64B flit.
    in_dm = ly.DmTensor(
        name="x_bf16",
        scalar=BF16,
        chip=ONE,
        cluster=cl2,
        slice=sl_pad,
        element=Pair(left=row, right=Modulo(inner=hid, modulo=128)),
    )
    out_dm = ly.DmTensor(
        name="q_fp8",
        scalar=FP8,
        chip=ONE,
        cluster=cl2,
        slice=sl_pad,
        element=Pair(
            left=Modulo(inner=row, modulo=8),
            right=Pair(left=Stride(inner=row, stride=8), right=Modulo(inner=hid, modulo=128)),
        ),
    )
    out_sc = ly.DmTensor(
        name="q_fp8_scale",
        scalar=F32,
        chip=ONE,
        cluster=cl2,
        slice=sl_pad,
        element=Pair(left=Stride(inner=Modulo(inner=hid, modulo=128), stride=128), right=row),
    )
    run = Run(
        bind="q_fp8",
        op="Transfer",
        named="op:9",
        position=(At(step=0),),
        operands=(Operand(name="x_bf16"),),
        output="q_fp8",
        exec_method=DirectMethod(tu=MAIN),
    )
    items: tuple[work.Item, ...] = (
        work.Ve("op:9", 262144, 1, MAIN, slice_ops=8192),
        work.Te("op:9", 8192, 64, FP8, slice_bytes=256),
    )
    layouts = {"x_bf16": in_dm, "q_fp8": out_dm, "q_fp8_scale": out_sc}
    plans = layout_space.compute_slice_plans(run, layouts, [sizes], m, items)
    assert len(plans) == 2
    base_real = spacetime.TensorRealization(
        spacetime.ClusterSharding.OUT_CLUSTER,
        spacetime.TrfOperand.ACTIVATION,
        out_dm,
        0,
        (spacetime.TransferPlan(TransferKind.DIRECT, None, items),),
        True,
    )
    base_dur = spacetime.realization_delta(base_real, 1.0, MemoryContention.UNCONTENDED, m).duration
    for plan_per_shape in plans:
        real = plan_per_shape[0]
        assert isinstance(real.output, ly.DmTensor)
        assert real.output.slice.allocated(sizes) <= 256
        assert real.output.slice_size(sizes) % 64 == 0
        assert real.input_layouts and real.input_layouts[0][0] == "x_bf16"
        rc = spacetime.realization_delta(real, 1.0, MemoryContention.UNCONTENDED, m)
        assert rc.duration.midpoint < base_dur.midpoint

    # P=2 SwiGlu replaces Padding(1, 2, Top) completely with axis % 2.
    pad2 = Padding(inner=ONE, padding=2, padding_kind=PaddingKind.TOP)
    sw_sl = Pair(left=Stride(inner=hid, stride=32), right=pad2)
    sw_el = Pair(left=row, right=Modulo(inner=hid, modulo=32))
    sw_in = ly.DmTensor(name="g_in", scalar=BF16, chip=ONE, cluster=cl2, slice=sw_sl, element=sw_el)
    sw_out = ly.DmTensor(
        name="sw_o", scalar=BF16, chip=ONE, cluster=cl2, slice=sw_sl, element=sw_el
    )
    sw_run = Run(
        bind="sw_o",
        op="SwiGlu",
        named="op:52",
        position=(At(step=0),),
        operands=(Operand(name="g_in"),),
        output="sw_o",
        exec_method=DirectMethod(tu=MAIN),
    )
    sw_items: tuple[work.Item, ...] = (work.Ve("op:52", 131072, 1, MAIN, slice_ops=4096),)
    sw_plans = layout_space.compute_slice_plans(
        sw_run, {"g_in": sw_in, "sw_o": sw_out}, [sizes], m, sw_items
    )
    assert len(sw_plans) == 1
    assert isinstance(sw_plans[0][0].output, ly.DmTensor)
    assert "Padding" not in repr(sw_plans[0][0].output.slice)


def test_hbm_layout_plans_enumerates_sector_aligned_hbm_intermediates() -> None:
    """`hbm_layout_plans` emits 256B-sector-aligned HbmLayout choices for sub-256B HBM writes."""
    m = Machine()
    sizes = {"RowCap": 1024, "RowTile": 64, "Hidden": 4096, "Head": 128}
    rc = Symbol(symbol="RowCap", size=1024)
    rt = Symbol(symbol="RowTile", size=64)
    hid = Symbol(symbol="Hidden", size=4096)
    head = Symbol(symbol="Head", size=128)
    cl2 = Broadcast(size=2)

    src_dm = ly.DmTensor(
        name="add_dm",
        scalar=BF16,
        chip=ONE,
        cluster=cl2,
        slice=Stride(inner=hid, stride=16),
        element=Pair(left=rt, right=Modulo(inner=hid, modulo=16)),
    )
    dst_hbm = ly.HbmTensor(name="mid_hbm", scalar=BF16, chip=ONE, element=Pair(left=rc, right=hid))
    run = Run(
        bind="mid_hbm",
        op="TileStore",
        named="op:37",
        position=(At(step=0),),
        operands=(Operand(name="buf"), Operand(name="add_dm")),
        output="mid_hbm",
        exec_method=TdmaMethod(),
    )
    plans = layout_space.hbm_layout_plans(run, {"add_dm": src_dm, "mid_hbm": dst_hbm}, [sizes], m)
    assert len(plans) >= 1
    alt = plans[0][0].output
    assert isinstance(alt, ly.HbmTensor)
    assert alt.name == "mid_hbm"
    assert alt.element != dst_hbm.element
    assert alt.per_chip_size(sizes) == dst_hbm.per_chip_size(sizes)
    assert alt.axes() == dst_hbm.axes()
    hbm_it = plans[0][0].transfers[0].items[0]
    assert isinstance(hbm_it, work.Hbm) and hbm_it.burst == 256

    # Already 256B-aligned store (Head=128 bf16 = 256B) needs no HbmLayout rewrite.
    ok_dm = ly.DmTensor(
        name="ok_dm",
        scalar=BF16,
        chip=ONE,
        cluster=cl2,
        slice=Broadcast(size=64),
        element=Pair(left=rt, right=head),
    )
    ok_hbm = ly.HbmTensor(name="ok_hbm", scalar=BF16, chip=ONE, element=Pair(left=rc, right=head))
    ok_run = run.model_copy(
        update={
            "bind": "ok_hbm",
            "output": "ok_hbm",
            "operands": (Operand(name="b"), Operand(name="ok_dm")),
        }
    )
    assert (
        layout_space.hbm_layout_plans(ok_run, {"ok_dm": ok_dm, "ok_hbm": ok_hbm}, [sizes], m) == ()
    )


def test_pg_build_wires_slice_factor_and_boundary_transfers() -> None:
    """`pg.build()` exposes DM compute SliceFactor choices and prices upstream BoundaryTransfers."""
    m = Machine()
    hid = Symbol(symbol="Hidden", size=4096)
    row = Symbol(symbol="RowTile", size=64)
    cl2 = Broadcast(size=2)
    pad8 = Padding(inner=ONE, padding=8, padding_kind=PaddingKind.TOP)
    sl_pad = Pair(left=Stride(inner=hid, stride=128), right=pad8)
    el_in = Pair(left=row, right=Modulo(inner=hid, modulo=128))
    t_in = ly.DmTensor(name="x", scalar=BF16, chip=ONE, cluster=cl2, slice=sl_pad, element=el_in)
    t_out = ly.DmTensor(name="y", scalar=BF16, chip=ONE, cluster=cl2, slice=sl_pad, element=el_in)
    r0 = Run(
        bind="x",
        op="Transfer",
        named="op:0",
        position=(At(step=0),),
        operands=(),
        output="x",
        exec_method=DirectMethod(tu=MAIN),
    )
    r1 = Run(
        bind="y",
        op="Normalize",
        named="op:1",
        position=(At(step=0),),
        operands=(Operand(name="x"),),
        output="y",
        exec_method=DirectMethod(tu=MAIN),
    )
    sched = ScheduleIr(
        family="u::slice_factor_e2e",
        chips=1,
        counts=(),
        tensors=(t_in, t_out),
        body=(r0, r1),
    )
    v_ir = visa.VisaIr(
        "slice_factor_e2e",
        1,
        work.Graph(
            (
                work.Sram("op:0", 262144, 8, False, 32, slice_bytes=8192),
                work.Ve("op:1", 262144, 1, MAIN, slice_ops=8192),
            ),
            (work.Edge("op:0", "op:1", "data"),),
        ),
    )
    prog = pg.build(sched, v_ir, Envelope(()), m)
    op1_idx = next(i for i, o in enumerate(prog.parameters.operations) if o.named == "op:1")
    sf_choices = [c for c in prog.parameters.choices[op1_idx] if c.mapping is not None]
    assert len(sf_choices) >= 2
    assert len(prog.parameters.edge_transfers) >= 1
