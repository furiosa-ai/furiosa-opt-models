"""RED-to-GREEN TDD tests for generic `Fission` with runtime-axis HBM spill & remat."""

from __future__ import annotations

from furiosa_opt_scheduler.cost.transfer_synth import synth_op_items
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.space.sequence import loop_nests


def make_spill_schedule() -> tuple[sc.ScheduleIr, VisaIr]:
    """Builds a 2-stage tiled Row Fold with one HBM residual load and one Scaled<Dm, Dm> cut."""
    chip = mp.Broadcast(size=1)
    cl2 = mp.Broadcast(size=2)
    cap_sym = mp.Symbol(symbol="RowCap", size=1024)
    rt = mp.Symbol(symbol="RowTile", size=64)
    hid = mp.Symbol(symbol="Hidden", size=4096)
    inter = mp.Symbol(symbol="Intermediate", size=12288)
    og = mp.Symbol(symbol="OutGroups", size=8)

    hbm_res = sc.Hbm(scalar=mp.Scalar.BF16, chip=chip, element=mp.Pair(left=cap_sym, right=hid))
    dm_res = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=chip,
        cluster=cl2,
        slice=mp.Stride(inner=hid, stride=16),
        element=mp.Pair(left=rt, right=mp.Modulo(inner=hid, modulo=16)),
    )
    i768_384 = mp.Stride(inner=mp.Modulo(inner=inter, modulo=768), stride=384)
    i384 = mp.Modulo(inner=inter, modulo=384)
    i384_128 = mp.Stride(inner=i384, stride=128)
    q_sl = mp.Pair(
        left=og,
        right=mp.Pair(
            left=i768_384,
            right=mp.Pair(
                left=mp.Padding(inner=mp.Broadcast(size=1), padding=2),
                right=mp.Padding(inner=mp.Broadcast(size=1), padding=8),
            ),
        ),
    )
    q_data_el = mp.Pair(
        left=mp.Modulo(inner=rt, modulo=8),
        right=mp.Pair(left=mp.Stride(inner=rt, stride=8), right=i384),
    )
    q_sc_el = mp.Pair(left=i384_128, right=rt)
    dm_quant = sc.Scaled(
        data=sc.Dm(scalar=mp.Scalar.F8E4M3, chip=chip, cluster=cl2, slice=q_sl, element=q_data_el),
        scale=sc.Dm(scalar=mp.Scalar.F32, chip=chip, cluster=cl2, slice=q_sl, element=q_sc_el),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    trf_sl = mp.Pair(
        left=mp.Stride(inner=hid, stride=256),
        right=mp.Pair(left=og, right=i768_384),
    )
    trf_down = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3,
            chip=chip,
            cluster=cl2,
            slice=trf_sl,
            lane=mp.Modulo(inner=rt, modulo=8),
            element=mp.Pair(left=mp.Stride(inner=rt, stride=8), right=i384),
        ),
        scale=sc.Vrf(
            scalar=mp.Scalar.F32,
            chip=chip,
            cluster=cl2,
            slice=trf_sl,
            element=q_sc_el,
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    trf_up_sl = mp.Pair(left=og, right=mp.Stride(inner=hid, stride=128))
    trf_up = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3,
            chip=chip,
            cluster=cl2,
            slice=trf_up_sl,
            lane=mp.Modulo(inner=rt, modulo=8),
            element=mp.Pair(
                left=mp.Stride(inner=rt, stride=8), right=mp.Modulo(inner=hid, modulo=128)
            ),
        ),
        scale=sc.Vrf(
            scalar=mp.Scalar.F32,
            chip=chip,
            cluster=cl2,
            slice=trf_up_sl,
            element=mp.Pair(
                left=mp.Stride(inner=mp.Modulo(inner=hid, modulo=128), stride=128), right=rt
            ),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )

    values: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): hbm_res,
        sc.ValId(1): hbm_res,
        sc.ValId(2): hbm_res,
        sc.ValId(3): dm_res,
        sc.ValId(4): trf_up,
        sc.ValId(5): dm_quant,
        sc.ValId(6): trf_down,
        sc.ValId(7): dm_res,
        sc.ValId(8): dm_res,
        sc.ValId(9): hbm_res,
        sc.ValId(10): hbm_res,
    }
    loop_t = sc.Idx(index=sc.Loop(var="t"))
    main_dir = mt.DirectMethod(tu=work.ComputeUnit.MAIN)
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(
            sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(9), out=sc.ValId(10)),
        ),
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                params=(sc.TensorParam(tensor=dm_res),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), loop_t),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Transfer",
                params=(sc.TensorParam(tensor=trf_up),),
                method=main_dir,
                args=(sc.Val(val=sc.ValId(3)),),
                outs=(sc.ValId(4),),
            ),
            sc.Op(
                id=sc.OpId(2),
                op="Contract",
                params=(sc.TensorParam(tensor=dm_quant),),
                method=main_dir,
                args=(sc.Val(val=sc.ValId(4)),),
                outs=(sc.ValId(5),),
            ),
            sc.Op(
                id=sc.OpId(3),
                op="Transfer",
                params=(sc.TensorParam(tensor=trf_down),),
                method=main_dir,
                args=(sc.Val(val=sc.ValId(5)),),
                outs=(sc.ValId(6),),
            ),
            sc.Op(
                id=sc.OpId(4),
                op="Contract",
                params=(sc.TensorParam(tensor=dm_res),),
                method=main_dir,
                args=(sc.Val(val=sc.ValId(6)),),
                outs=(sc.ValId(7),),
            ),
            sc.Op(
                id=sc.OpId(5),
                op="Add",
                params=(),
                method=main_dir,
                args=(sc.Val(val=sc.ValId(3)), sc.Val(val=sc.ValId(7))),
                outs=(sc.ValId(8),),
            ),
            sc.Op(
                id=sc.OpId(6),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm_res),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(2)), loop_t, sc.Val(val=sc.ValId(8))),
                outs=(sc.ValId(9),),
                aliases=((0, 0),),
            ),
        ),
    )
    ir = sc.ScheduleIr(
        family="spill_test",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(10),),
        values=values,
        body=(sc.Empty(out=sc.ValId(1)), fold),
    )
    visa = VisaIr(
        function="spill_test",
        chips=1,
        ops={
            sc.OpId(2): OpWork(items=(work.Dpe("op:2", 1024 * 64, 64, mp.Scalar.F8E4M3),)),
            sc.OpId(4): OpWork(items=(work.Dpe("op:4", 1024 * 64, 64, mp.Scalar.F8E4M3),)),
        },
    )
    return ir, visa


def test_fission_spill_rematerializes_hbm_load_and_spills_scaled_dm() -> None:
    """`Fission` rematerializes pure HBM tile loads and spills crossing `Scaled<Dm, Dm>` via HBM."""
    ir, _ = make_spill_schedule()
    assert isinstance(ir.check(), Ok)
    res = rw.apply(ir, rw.Fission(axis="Row", cut=3, index=0), Machine())
    assert isinstance(res, Ok), f"expected Ok, got {res}"
    fiss = res.value
    assert isinstance(fiss.check(), Ok), f"SSA check failed: {fiss.check()}"

    empties = [st for st in fiss.body if isinstance(st, sc.Empty)]
    folds = [st for st in fiss.body if isinstance(st, sc.Fold)]
    assert len(folds) == 2
    assert len(empties) == 2
    spill_vt = fiss.values[empties[1].out]
    assert isinstance(spill_vt, sc.Scaled)
    assert isinstance(spill_vt.data, sc.Hbm)
    assert isinstance(spill_vt.scale, sc.Hbm)
    assert spill_vt.data.per_chip_size() == 1024 * 12288
    assert spill_vt.scale.per_chip_size() == 1024 * 96 * 4

    f2_ops = collect_ops(folds[1].body)
    remat_loads = [
        op
        for op in f2_ops
        if op.is_transfer
        and op.args
        and isinstance(op.args[0], sc.Val)
        and op.args[0].val == sc.ValId(0)
    ]
    assert len(remat_loads) == 1

    t1 = rw.apply(fiss, rw.Tile(axis="Row", factor=256, index=0), Machine())
    assert isinstance(t1, Ok), f"Tile 256 on Fold 1 failed: {t1}"
    t2 = rw.apply(t1.value, rw.Tile(axis="Row", factor=64, index=1), Machine())
    assert isinstance(t2, Ok), f"Tile 64 on Fold 2 failed: {t2}"
    assert isinstance(t2.value.check(), Ok)
    rust = emit_rust(t2.value)
    assert "row_tiles_256" in rust
    assert "row_tiles_64" in rust


def test_synth_op_items_prices_tiled_hbm_write_and_read_per_tile() -> None:
    """3-arg aliased HBM tile writes and 2-arg HBM tile reads price 1 tile, not full `RowCap`."""
    mach = Machine()
    chip = mp.Broadcast(size=1)
    cap_sym = mp.Symbol(symbol="RowCap", size=1024)
    rt = mp.Symbol(symbol="RowTile", size=64)
    hid = mp.Symbol(symbol="Hidden", size=4096)
    hbm_t = sc.Hbm(scalar=mp.Scalar.BF16, chip=chip, element=mp.Pair(left=cap_sym, right=hid))
    dm_t = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=chip,
        cluster=mp.Broadcast(size=2),
        slice=mp.Stride(inner=hid, stride=16),
        element=mp.Pair(left=rt, right=mp.Modulo(inner=hid, modulo=16)),
    )
    loop_t = sc.Idx(index=sc.Loop(var="t"))
    wr_op = sc.Op(
        id=sc.OpId(10),
        op="Transfer",
        params=(sc.TensorParam(tensor=hbm_t),),
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), loop_t, sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
        aliases=((0, 0),),
    )
    wr_items = synth_op_items(
        wr_op, {sc.ValId(0): hbm_t, sc.ValId(1): dm_t}, hbm_t, mt.TdmaMethod(), ({}, mach)
    )
    assert len(wr_items) == 1
    assert isinstance(wr_items[0], work.Hbm)
    assert wr_items[0].direction is work.HbmDirection.WRITE
    assert wr_items[0].bytes_count == dm_t.per_chip_size()

    rd_op = sc.Op(
        id=sc.OpId(11),
        op="Transfer",
        params=(sc.TensorParam(tensor=dm_t),),
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), loop_t),
        outs=(sc.ValId(1),),
    )
    rd_items = synth_op_items(rd_op, {sc.ValId(0): hbm_t}, dm_t, mt.TdmaMethod(), ({}, mach))
    assert len(rd_items) == 1
    assert isinstance(rd_items[0], work.Hbm)
    assert rd_items[0].direction is work.HbmDirection.READ
    assert rd_items[0].bytes_count == dm_t.per_chip_size()


def test_loop_nests_proposes_heterogeneous_tile_fission_bounded() -> None:
    """`loop_nests` proposes <= 2 spill-fission nests on heterogeneous TRF and 0 on homogeneous."""
    ir, visa = make_spill_schedule()
    mach = Machine()
    nests = loop_nests(ir, visa, mach).items
    fiss_nests = [d for d in nests if any(isinstance(r, rw.Fission) for r in d.steps)]
    assert 1 <= len(fiss_nests) <= 2

    # Homogeneous TRF: replace Fold 2's 24 KiB TRF with the same 8 KiB TRF width as Fold 1.
    hom_vals = dict(ir.values)
    hom_vals[sc.ValId(6)] = ir.values[sc.ValId(4)]
    hom_ir = ir.model_copy(update={"values": hom_vals})
    hom_nests = loop_nests(hom_ir, visa, mach).items
    hom_fiss = [d for d in hom_nests if any(isinstance(r, rw.Fission) for r in d.steps)]
    assert len(hom_fiss) == 0
