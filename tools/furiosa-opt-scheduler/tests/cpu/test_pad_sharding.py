"""RED-to-GREEN TDD tests for idle-slice sharding (partial pad, Act scatter, Weight RowSplit)."""

from __future__ import annotations

from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.search.space.tensor import slice_factor_choices, tensor_choices


def test_slice_factor_shards_existing_axis_into_partial_padding() -> None:
    """`slice_factor_choices` shards `RowTile` already in `slice` into `1#2` + `16#32` (`k=4`)."""
    mach = Machine()
    chip = mp.Broadcast(size=1)
    heads = mp.Symbol(symbol="Heads", size=8)
    head = mp.Symbol(symbol="Head", size=128)
    rt = mp.Symbol(symbol="RowTile", size=128)
    cl = mp.Stride(inner=heads, stride=4)
    sl = mp.Pair(
        left=mp.Padding(inner=mp.Broadcast(size=1), padding=2),
        right=mp.Pair(
            left=mp.Modulo(inner=heads, modulo=4),
            right=mp.Padding(inner=mp.Stride(inner=rt, stride=8), padding=32),
        ),
    )
    el = mp.Pair(left=mp.Modulo(inner=rt, modulo=8), right=head)
    dm = sc.Dm(scalar=mp.Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=el)
    gain = sc.Dm(scalar=mp.Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=head)
    op = sc.Op(
        id=sc.OpId(0),
        op="Normalize",
        params=(sc.AxisParam(axis=head), sc.IntParam(value=1)),
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    ir = sc.ScheduleIr(
        family="pad_norm",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): dm, sc.ValId(1): gain, sc.ValId(2): dm},
        body=(op,),
    )
    visa = VisaIr(
        function="pad_norm",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                items=(
                    work.Ve(
                        "op:0",
                        128 * 1024,
                        1,
                        work.ComputeUnit.MAIN,
                        dtype=mp.Scalar.BF16,
                        slice_ops=1024,
                    ),
                )
            )
        },
    )
    sh = Shape((("Row", 1024),))
    choices = slice_factor_choices(op, ir, visa, sh, mach)
    eff = {"Heads": 8, "Head": 128, "RowTile": 128}
    full = [
        c
        for c in choices
        if isinstance(c.out_layout, sc.Dm)
        and c.out_layout.slice.logical(eff) == 256
        and c.out_layout.element.allocated(eff) == 2 * 128
    ]
    assert full, f"expected 256-slice k=4 choice, got {len(choices)} choices"
    ve_it = full[0].work[0] if full[0].work else None
    assert isinstance(ve_it, work.Ve) and ve_it.slice_ops == 256


def test_act_scatter_fills_pad_in_contract_dst_slice() -> None:
    """`Act-in-TRF` `Contract` fills `1#2` pad in `DstSlice` with `RowTile / 8 % 2` (256 slices)."""
    mach = Machine()
    chip, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    rt = mp.Symbol(symbol="RowTile", size=64)
    hid = mp.Symbol(symbol="Hidden", size=4096)
    inter = mp.Symbol(symbol="Intermediate", size=12288)
    og = mp.Symbol(symbol="OutGroups", size=8)

    trf_sl = mp.Pair(left=og, right=mp.Stride(inner=hid, stride=128))
    act_trf = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3,
            chip=chip,
            cluster=cl2,
            slice=trf_sl,
            lane=mp.Modulo(inner=rt, modulo=8),
            element=mp.Pair(
                left=mp.Stride(inner=rt, stride=8), right=mp.Modulo(inner=hid, modulo=128)
            ),
        ),
        scale=sc.Vrf(
            scalar=mp.Scalar.F32,
            chip=chip,
            cluster=cl2,
            slice=trf_sl,
            element=mp.Pair(
                left=mp.Stride(inner=mp.Modulo(inner=hid, modulo=128), stride=128), right=rt
            ),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    wt_sl = mp.Pair(
        left=mp.Stride(inner=mp.Modulo(inner=inter, modulo=6144), stride=768),
        right=mp.Stride(inner=hid, stride=128),
    )
    wt_dm = sc.Scaled(
        data=sc.Dm(
            scalar=mp.Scalar.F8E4M3,
            chip=chip,
            cluster=mp.Stride(inner=inter, stride=6144),
            slice=wt_sl,
            element=mp.Pair(
                left=mp.Modulo(inner=inter, modulo=768), right=mp.Modulo(inner=hid, modulo=128)
            ),
        ),
        scale=sc.Dm(
            scalar=mp.Scalar.F32,
            chip=chip,
            cluster=mp.Stride(inner=inter, stride=6144),
            slice=wt_sl,
            element=mp.Pair(
                left=mp.Modulo(inner=inter, modulo=768),
                right=mp.Stride(inner=mp.Modulo(inner=hid, modulo=128), stride=128),
            ),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    w_sc = sc.Vrf(
        scalar=mp.Scalar.F32,
        chip=chip,
        cluster=cl2,
        slice=trf_sl,
        element=mp.Pair(
            left=mp.Modulo(inner=inter, modulo=768),
            right=mp.Stride(inner=mp.Modulo(inner=hid, modulo=128), stride=128),
        ),
    )
    dst_sl = mp.Pair(
        left=og,
        right=mp.Pair(
            left=mp.Stride(inner=mp.Modulo(inner=inter, modulo=768), stride=384),
            right=mp.Pair(
                left=mp.Padding(inner=mp.Broadcast(size=1), padding=2),
                right=mp.Stride(inner=mp.Modulo(inner=inter, modulo=128), stride=16),
            ),
        ),
    )
    dst_el = mp.Pair(
        left=rt,
        right=mp.Pair(
            left=mp.Stride(inner=mp.Modulo(inner=inter, modulo=384), stride=128),
            right=mp.Modulo(inner=inter, modulo=16),
        ),
    )
    dst_dm = sc.Dm(scalar=mp.Scalar.BF16, chip=chip, cluster=cl2, slice=dst_sl, element=dst_el)
    op = sc.Op(
        id=sc.OpId(0),
        op="Contract",
        params=(sc.TensorParam(tensor=dst_dm),),
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(2))),
        outs=(sc.ValId(3),),
    )
    ir = sc.ScheduleIr(
        family="act_scatter",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1), sc.ValId(2)),
        outputs=(sc.ValId(3),),
        values={sc.ValId(0): act_trf, sc.ValId(1): wt_dm, sc.ValId(2): w_sc, sc.ValId(3): dst_dm},
        body=(op,),
    )
    visa = VisaIr(
        function="act_scatter",
        chips=1,
        ops={
            sc.OpId(0): OpWork(
                items=(
                    work.Dpe("op:0", 3221225472, mp.Scalar.F8E4M3, work.ComputeUnit.MAIN),
                    work.Te("op:0", 1572864, 1, mp.Scalar.BF16, slice_bytes=768),
                )
            )
        },
    )
    eff = {"RowTile": 64, "Hidden": 4096, "Intermediate": 12288, "OutGroups": 8}
    choices = tensor_choices(op, ir, visa, Shape((("Row", 1024),)), mach).items
    full = [
        c
        for c in choices
        if isinstance(c.out_layout, sc.Dm)
        and c.out_layout.slice.logical(eff) == 256
        and c.out_layout.element.allocated(eff) == 32 * 48
    ]
    assert full, f"expected 256-slice act scatter choice, got {len(choices)} choices"
    te_it = next((it for it in (full[0].work or ()) if isinstance(it, work.Te)), None)
    assert te_it is not None and te_it.slice_bytes == 384


def test_weight_bcast_role_shards_padded_weight_across_rows() -> None:
    """Padded `1#2` weight `Contract` gets 256-slice Weight-in-TRF `RowSplit(2)` with 2x DPE."""
    mach = Machine()
    chip, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    rt = mp.Symbol(symbol="RowTile", size=128)
    hid = mp.Symbol(symbol="Hidden", size=4096)
    kv = mp.Symbol(symbol="KvWidth", size=1024)
    heads = mp.Symbol(symbol="Heads", size=8)
    head = mp.Symbol(symbol="Head", size=128)
    og = mp.Symbol(symbol="OutGroups", size=8)

    act_dm_sl = mp.Pair(left=mp.Broadcast(size=8), right=mp.Stride(inner=hid, stride=128))
    act_dm = sc.Scaled(
        data=sc.Dm(
            scalar=mp.Scalar.F8E4M3,
            chip=chip,
            cluster=cl2,
            slice=act_dm_sl,
            element=mp.Pair(
                left=mp.Modulo(inner=rt, modulo=8),
                right=mp.Pair(
                    left=mp.Stride(inner=rt, stride=8), right=mp.Modulo(inner=hid, modulo=128)
                ),
            ),
        ),
        scale=sc.Dm(
            scalar=mp.Scalar.F32,
            chip=chip,
            cluster=cl2,
            slice=act_dm_sl,
            element=mp.Pair(
                left=mp.Stride(inner=mp.Modulo(inner=hid, modulo=128), stride=128), right=rt
            ),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    act_trf_sl = mp.Pair(left=og, right=mp.Stride(inner=hid, stride=128))
    act_trf = sc.Scaled(
        data=sc.Trf(
            scalar=mp.Scalar.F8E4M3,
            chip=chip,
            cluster=cl2,
            slice=act_trf_sl,
            lane=mp.Modulo(inner=rt, modulo=8),
            element=mp.Pair(
                left=mp.Stride(inner=rt, stride=8), right=mp.Modulo(inner=hid, modulo=128)
            ),
        ),
        scale=sc.Vrf(
            scalar=mp.Scalar.F32,
            chip=chip,
            cluster=cl2,
            slice=act_trf_sl,
            element=mp.Pair(
                left=mp.Stride(inner=mp.Modulo(inner=hid, modulo=128), stride=128), right=rt
            ),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    wt_sl = mp.Pair(
        left=mp.Padding(inner=mp.Broadcast(size=1), padding=2),
        right=mp.Pair(
            left=mp.Stride(inner=mp.Modulo(inner=kv, modulo=512), stride=128),
            right=mp.Stride(inner=hid, stride=128),
        ),
    )
    wt_dm = sc.Scaled(
        data=sc.Dm(
            scalar=mp.Scalar.F8E4M3,
            chip=chip,
            cluster=mp.Stride(inner=kv, stride=512),
            slice=wt_sl,
            element=mp.Pair(left=head, right=mp.Modulo(inner=hid, modulo=128)),
        ),
        scale=sc.Dm(
            scalar=mp.Scalar.F32,
            chip=chip,
            cluster=mp.Stride(inner=kv, stride=512),
            slice=wt_sl,
            element=mp.Pair(
                left=head, right=mp.Stride(inner=mp.Modulo(inner=hid, modulo=128), stride=128)
            ),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )
    w_sc = sc.Vrf(
        scalar=mp.Scalar.F32,
        chip=chip,
        cluster=cl2,
        slice=act_trf_sl,
        element=mp.Pair(
            left=head, right=mp.Stride(inner=mp.Modulo(inner=hid, modulo=128), stride=128)
        ),
    )
    out_sl = mp.Pair(
        left=mp.Padding(inner=mp.Broadcast(size=1), padding=2),
        right=mp.Pair(
            left=mp.Modulo(inner=heads, modulo=4),
            right=mp.Padding(inner=mp.Stride(inner=rt, stride=8), padding=32),
        ),
    )
    out_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=chip,
        cluster=mp.Stride(inner=heads, stride=4),
        slice=out_sl,
        element=mp.Pair(left=mp.Modulo(inner=rt, modulo=8), right=head),
    )
    op_trf = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        params=(sc.TensorParam(tensor=act_trf),),
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    op_sc = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        params=(sc.TensorParam(tensor=w_sc),),
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(3),),
    )
    op_ct = sc.Op(
        id=sc.OpId(2),
        op="Contract",
        params=(sc.TensorParam(tensor=out_dm),),
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(3))),
        outs=(sc.ValId(4),),
    )
    ir = sc.ScheduleIr(
        family="kv_rowsplit",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(2)),
        outputs=(sc.ValId(4),),
        values={
            sc.ValId(0): act_dm,
            sc.ValId(1): act_trf,
            sc.ValId(2): wt_dm,
            sc.ValId(3): w_sc,
            sc.ValId(4): out_dm,
        },
        body=(op_trf, op_sc, op_ct),
    )
    visa = VisaIr(
        function="kv_rowsplit",
        chips=1,
        ops={
            sc.OpId(2): OpWork(
                (work.Dpe("op:2", 536870912, mp.Scalar.F8E4M3, work.ComputeUnit.MAIN),)
            )
        },
    )
    eff = {"RowTile": 128, "Hidden": 4096, "KvWidth": 1024, "Heads": 8, "Head": 128, "OutGroups": 8}
    choices = tensor_choices(op_ct, ir, visa, Shape((("Row", 1024),)), mach).items
    full = [
        c
        for c in choices
        if isinstance(wt_v := c.in_layouts.get(sc.ValId(2)), sc.Scaled)
        and isinstance(wt_v.data, sc.Trf)
        and wt_v.data.slice.logical(eff) == 256
    ]
    assert full, f"expected 256-slice Weight-in-TRF choice, got {len(choices)} choices"
    dpe_it = next((it for it in (full[0].work or ()) if isinstance(it, work.Dpe)), None)
    assert dpe_it is not None and dpe_it.macs == 268435456
    assert any(
        isinstance(c.out_layout, sc.Dm) and c.out_layout.slice.logical(eff) == 256 for c in full
    )
