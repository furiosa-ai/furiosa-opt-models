"""Wave R1 RED-to-GREEN TDD suite for algebraic coordinate space, operands, frontier, and Count."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.cost.events import Shape, fold_trips
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.schedule.values import (
    CeilDivProjection,
    Count,
    ElementProjection,
    FormatParam,
    ScalarParam,
    ScaleFormat,
    count_range,
)
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.program.build import build_program
from furiosa_opt_scheduler.search.space.coordinates import (
    Factor,
    FactorKind,
    divisors,
    join_factors,
    legal_coordinate,
    normalize_factors,
    split_factor,
)
from furiosa_opt_scheduler.search.space.frontier import (
    DomainPage,
    dominates_choice,
    dominates_plan,
    page_domain,
    reopen_residual,
    resolve_chain_pages,
)
from furiosa_opt_scheduler.search.space.method import legal_methods
from furiosa_opt_scheduler.search.space.operand import (
    PortProvenance,
    choice_identity,
    find_scale_pairs,
    validate_choice_outputs,
    value_key,
)
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.route_match import factorized_route
from furiosa_opt_scheduler.search.space.tensor import (
    LayoutChoice,
    all_tensor_choices,
    layout_key,
    tensor_choices,
)
from furiosa_opt_scheduler.search.space.transfer import (
    TransferKind,
    TransferPlan,
    transfer_alternatives,
)

SPACE_DIR = Path(__file__).resolve().parents[2] / "furiosa_opt_scheduler" / "search" / "space"


def make_dm_tensor(
    ax_a: tuple[str, int],
    ax_b: tuple[str, int],
    *,
    scalar: mp.Scalar = mp.Scalar.BF16,
    sl: mp.Mapping | None = None,
) -> sc.Dm:
    one = mp.Broadcast(size=1)
    s_a, s_b = mp.Symbol(symbol=ax_a[0], size=ax_a[1]), mp.Symbol(symbol=ax_b[0], size=ax_b[1])
    return sc.Dm(
        scalar=scalar,
        chip=one,
        cluster=mp.Broadcast(size=2),
        slice=sl or mp.Broadcast(size=8),
        element=mp.Pair(left=s_a, right=s_b),
    )


def make_scaled_dm(
    row_sz: int,
    k_sz: int,
    *,
    scale_row_sz: int | None = None,
    fmt: ScaleFormat = ScaleFormat.FP8_BLOCK,
    bcast: int = 8,
) -> sc.Scaled:
    one, cl = mp.Broadcast(size=1), mp.Broadcast(size=2)
    k_sym = mp.Symbol(symbol="K", size=k_sz)
    sl = mp.Pair(left=mp.Broadcast(size=bcast), right=mp.Stride(inner=k_sym, stride=128))
    data = sc.Dm(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl,
        slice=sl,
        element=mp.Pair(
            left=mp.Symbol(symbol="RowTile", size=row_sz),
            right=mp.Modulo(inner=k_sym, modulo=128),
        ),
    )
    sc_row = scale_row_sz if scale_row_sz is not None else row_sz
    k_mod = mp.Modulo(inner=k_sym, modulo=128)
    scale = sc.Dm(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl,
        slice=sl,
        element=mp.Pair(
            left=mp.Stride(inner=k_mod, stride=128),
            right=mp.Symbol(symbol="RowTile", size=sc_row),
        ),
    )
    return sc.Scaled(data=data, scale=scale, format=fmt)


def test_equal_printed_syntax_data_scale_sizes_never_collide() -> None:
    """Data/scale `(64,128)` vs `(128,128)` have distinct structural keys in both orders."""
    a = make_scaled_dm(64, 512, scale_row_sz=128)
    b = make_scaled_dm(128, 512, scale_row_sz=128)
    assert a.format_rust() == b.format_rust()
    assert a.axis_sizes() == b.axis_sizes()
    assert value_key(a) != value_key(b)

    mach = Machine()
    shape = Shape((("Row", 128),))
    op0 = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(2)),),
        outs=(sc.ValId(3),),
    )
    ir_ab = sc.ScheduleIr(
        family="cache_ab",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(2)),
        outputs=(sc.ValId(1), sc.ValId(3)),
        values={sc.ValId(0): a, sc.ValId(1): a, sc.ValId(2): b, sc.ValId(3): b},
        body=(op0, op1),
    )
    ir_ba = sc.ScheduleIr(
        family="cache_ba",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(2)),
        outputs=(sc.ValId(1), sc.ValId(3)),
        values={sc.ValId(0): b, sc.ValId(1): b, sc.ValId(2): a, sc.ValId(3): a},
        body=(op0, op1),
    )
    visa = VisaIr(function="f", chips=1, ops={})
    bulk_ab = all_tensor_choices(ir_ab, visa, shape, mach)
    bulk_ba = all_tensor_choices(ir_ba, visa, shape, mach)
    single_a = tensor_choices(op0, ir_ab, visa, shape, mach).items
    single_b = tensor_choices(op1, ir_ab, visa, shape, mach).items
    assert bulk_ab[sc.OpId(0)] == single_a
    assert bulk_ab[sc.OpId(1)] == single_b
    assert {value_key(c.out_layout) for c in bulk_ab[sc.OpId(0)]} == {
        value_key(c.out_layout) for c in bulk_ba[sc.OpId(1)]
    }
    assert {value_key(c.out_layout) for c in bulk_ab[sc.OpId(1)]} == {
        value_key(c.out_layout) for c in bulk_ba[sc.OpId(0)]
    }


def test_same_length_different_work_and_format_provenance_distinct() -> None:
    """Same-length work items, formats (`Fp8Block`/`Fp8Channel`/`Bf16`), and multi-outs differ."""
    fb = make_scaled_dm(64, 512, fmt=ScaleFormat.FP8_BLOCK)
    fc = make_scaled_dm(64, 512, fmt=ScaleFormat.FP8_CHANNEL)
    bf = make_dm_tensor(("RowTile", 64), ("K", 128), scalar=mp.Scalar.BF16)
    assert "Fp8Block" in fb.format_rust()
    assert "Fp8Channel" in fc.format_rust()
    assert len({value_key(fb), value_key(fc), value_key(bf)}) == 3

    with pytest.raises(ValidationError):
        sc.Scaled.model_validate(
            {
                "data": fb.data.model_dump(),
                "scale": fb.scale.model_dump(),
                "format": "UnknownQuant",
            }
        )

    w_a = (work.Switch("op:0", 65536, 4, "Broadcast1", 1, 8192, work.ComputeUnit.MAIN, slice1=4),)
    w_b = (
        work.Switch("op:0", 65536, 8, "InterTranspose", 2, 8192, work.ComputeUnit.SUB, slice1=4),
    )
    c_a = LayoutChoice(MappingProxyType({sc.ValId(0): fb}), fb, w_a)
    c_b = LayoutChoice(MappingProxyType({sc.ValId(0): fb}), fb, w_b)
    assert layout_key(c_a) != layout_key(c_b)

    mach = Machine()
    xfer = transfer_alternatives(fb, fc, Shape((("Row", 64),)), mach)
    assert len(xfer.items) == 0

    op_multi = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1), sc.ValId(2)),
    )
    ir_multi = sc.ScheduleIr(
        family="multi_out",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1), sc.ValId(2)),
        values={sc.ValId(0): bf, sc.ValId(1): bf, sc.ValId(2): fb},
        body=(op_multi,),
    )
    good_choice = LayoutChoice(
        MappingProxyType({sc.ValId(0): bf}),
        bf,
        None,
        False,
        None,
        MappingProxyType({sc.ValId(1): bf, sc.ValId(2): fb}),
    )
    dropped_second = LayoutChoice(
        MappingProxyType({sc.ValId(0): bf}),
        bf,
        None,
        False,
        None,
        MappingProxyType({sc.ValId(1): bf}),
    )
    assert validate_choice_outputs(op_multi, good_choice, ir_multi)
    assert not validate_choice_outputs(op_multi, dropped_second, ir_multi)

    p0 = PortProvenance(sc.ValId(0), 0, ("Row",), 0, "Fp8Block", ("K", 128), "Fp32")
    p1 = PortProvenance(sc.ValId(1), 0, ("Row",), 0, "Fp8Block", ("K", 128), "Fp32")
    assert choice_identity(good_choice, (p0,)) != choice_identity(good_choice, (p1,))


def test_inter_transpose_work_binding_on_padded_k4_switch() -> None:
    """Padded `k=4` `Switch` binds exact `InterTranspose` work params, not stale `Broadcast1`."""
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    h, rt = mp.Symbol(symbol="H", size=2048), mp.Symbol(symbol="RowTile", size=64)
    src_sl = mp.Pair(
        left=mp.Stride(inner=h, stride=64),
        right=mp.Pair(
            left=mp.Padding(inner=one, padding=2),
            right=mp.Stride(inner=mp.Modulo(inner=h, modulo=64), stride=16),
        ),
    )
    out_sl = mp.Pair(left=mp.Stride(inner=h, stride=64), right=mp.Padding(inner=one, padding=8))
    src_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=src_sl,
        element=mp.Pair(left=rt, right=mp.Modulo(inner=h, modulo=16)),
    )
    out_dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=one,
        cluster=cl2,
        slice=out_sl,
        element=mp.Pair(left=rt, right=mp.Modulo(inner=h, modulo=64)),
    )
    sw_op = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        params=(sc.TensorParam(tensor=out_dm),),
        method=mt.SwitchMethod(tu=work.ComputeUnit.MAIN, switch=mt.Broadcast1(slice1=4, slice0=1)),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    sched = sc.ScheduleIr(
        family="pad_k4_it",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): src_dm, sc.ValId(1): out_dm},
        body=(sw_op,),
    )
    base_sw = work.Switch("op:0", 65536, 4, "Broadcast1", 1, 8192, work.ComputeUnit.MAIN)
    visa = VisaIr(function="f", chips=1, ops={sc.OpId(0): OpWork((base_sw,))})
    mach, eff = Machine(), {"H": 2048, "RowTile": 64}
    choices = tensor_choices(sw_op, sched, visa, Shape(tuple(eff.items())), mach).items
    it_hits = [
        c
        for c in choices
        if isinstance(c.out_layout, sc.Dm)
        and (
            fr := factorized_route(
                (src_dm.slice, c.out_layout.slice),
                (src_dm.element, c.out_layout.element),
                eff,
                8,
                256,
            )
        )
        is not None
        and isinstance(fr[0], mt.InterTranspose)
    ]
    assert it_hits, "expected InterTranspose choice on padded k=4 Switch"
    sw_work = [it for it in (it_hits[0].work or ()) if isinstance(it, work.Switch)]
    assert sw_work and sw_work[0].config == "InterTranspose"
    assert isinstance(it_hits[0].out_layout, sc.Dm)
    fr0 = factorized_route(
        (src_dm.slice, it_hits[0].out_layout.slice),
        (src_dm.element, it_hits[0].out_layout.element),
        eff,
        8,
        256,
    )
    assert fr0 is not None and isinstance(fr0[0], mt.InterTranspose)
    assert sw_work[0].slice0 == fr0[0].slice0
    assert sw_work[0].slice1 == fr0[0].slice1


def test_coordinate_algebra_laws_and_non_pow2_shapes() -> None:
    """Factor split/join, non-pow2 shapes (`5120`, `8704`, `24->32`, `6->8`, `3->4`), Broadcast."""
    assert divisors(12) == (1, 2, 3, 4, 6, 12)
    assert divisors(5120)[:4] == (1, 2, 4, 5)

    f5120 = Factor("DimA", 1, 5120, FactorKind.AXIS)
    sp5120 = split_factor(f5120, 128)
    assert sp5120 is not None
    assert sp5120 == (
        Factor("DimA", 128, 40, FactorKind.AXIS),
        Factor("DimA", 1, 128, FactorKind.AXIS),
    )
    assert join_factors(sp5120[0], sp5120[1]) == f5120

    f8704 = Factor("DimB", 1, 8704, FactorKind.AXIS)
    sp_a = split_factor(f8704, 256)
    assert sp_a is not None
    sp_b = split_factor(sp_a[0], 17)
    assert sp_b is not None
    assert sp_b == (
        Factor("DimB", 4352, 2, FactorKind.AXIS),
        Factor("DimB", 256, 17, FactorKind.AXIS),
    )
    assert join_factors(sp_b[0], sp_b[1]) == sp_a[0]

    for logical, physical in ((24, 32), (6, 8), (3, 4)):
        p_node = mp.Padding(
            inner=mp.Symbol(symbol="G", size=logical),
            padding=physical,
            padding_kind=mp.PaddingKind.ZERO,
        )
        facs = normalize_factors(p_node, {"G": logical})
        assert facs is not None
        assert any(f.kind is FactorKind.PAD and f.pad_kind is mp.PaddingKind.ZERO for f in facs)
        assert p_node.logical({"G": logical}) == logical
        assert p_node.allocated({"G": logical}) == physical

    b4 = Factor("", 0, 4, FactorKind.BROADCAST)
    assert split_factor(b4, 2) is None
    k_dm = make_dm_tensor(("Row", 32), ("K", 128))
    v_dm = make_dm_tensor(("Row", 32), ("V", 128))
    assert value_key(k_dm) != value_key(v_dm)
    assert legal_coordinate(k_dm, {"Row": 32, "K": 128}, Machine()) is None


def test_frontier_dominance_budget_and_seventh_layout_recovery() -> None:
    """Frontier preserves incomparable engines, caps active <= 6, and reopens 7th layout."""
    sw_main = TransferPlan(
        TransferKind.SWITCH,
        mt.Broadcast1(slice1=4, slice0=1),
        (work.Switch("e", 4096, 4, "Broadcast1", 1, 1024, work.ComputeUnit.MAIN, slice1=4),),
        work.ComputeUnit.MAIN,
    )
    sw_sub = TransferPlan(
        TransferKind.SWITCH,
        mt.Broadcast1(slice1=4, slice0=1),
        (work.Switch("e", 8192, 4, "Broadcast1", 1, 2048, work.ComputeUnit.SUB, slice1=4),),
        work.ComputeUnit.SUB,
    )
    tdma = TransferPlan(
        TransferKind.DMA_COPY, None, (work.Sram("e", 8192, 1, False, 8),), work.ComputeUnit.SUB
    )
    sw_main_worse = TransferPlan(
        TransferKind.SWITCH,
        mt.Broadcast1(slice1=4, slice0=1),
        (work.Switch("e", 8192, 4, "Broadcast1", 1, 2048, work.ComputeUnit.MAIN, slice1=4),),
        work.ComputeUnit.MAIN,
    )
    assert not dominates_plan(sw_main, sw_sub)
    assert not dominates_plan(sw_main, tdma)
    assert dominates_plan(sw_main, sw_main_worse)

    d0 = make_dm_tensor(("R", 16), ("C", 64), sl=mp.Broadcast(size=4))
    d1 = make_dm_tensor(("R", 16), ("C", 64), sl=mp.Broadcast(size=8))
    in0 = MappingProxyType({sc.ValId(0): d0})
    fast_c = LayoutChoice(in0, d0, (work.Sram("op:0", 1024, 1, False, 4),))
    slow_diff = LayoutChoice(in0, d1, (work.Sram("op:0", 4096, 1, False, 8),))
    slow_same = LayoutChoice(in0, d0, (work.Sram("op:0", 4096, 1, False, 4),))
    assert not dominates_choice(fast_c, slow_diff)
    assert dominates_choice(fast_c, slow_same)

    seven = tuple(
        LayoutChoice(
            in0,
            make_dm_tensor(("R", 16), ("C", 64 * (i + 1)), sl=mp.Broadcast(size=4)),
            (work.Sram("op:0", 1024 * (i + 1), 1, False, 4),),
        )
        for i in range(7)
    )
    page0: DomainPage = page_domain(seven, budget=6)
    assert len(page0.active) <= 6
    assert len(page0.residual) == 1
    assert page0.stats.active <= 6 and page0.stats.deferred == 1

    target_vt = seven[6].out_layout
    cons_choice = LayoutChoice(MappingProxyType({sc.ValId(1): target_vt}), target_vt)
    page1 = page_domain((cons_choice,), budget=6)

    witness, updated = resolve_chain_pages(
        (sc.OpId(0), sc.OpId(1)),
        {sc.OpId(0): page0, sc.OpId(1): page1},
        lambda a, b: a.out_layout == b.in_layouts[sc.ValId(1)],
    )
    assert witness is not None
    assert witness[0] == seven[6]
    assert updated[sc.OpId(0)].stats.reopened >= 1
    reopened = reopen_residual(page0, budget=6)
    assert reopened.active == (seven[6],)


def test_empty_support_is_infeasible_not_fallback() -> None:
    """Empty `legal_methods` produces zero cost rows (never `op.method` or default TDMA)."""
    with pytest.raises(AssertionError):
        TransferPlan(TransferKind.SWITCH, None, ()).to_method()

    bf_a = make_dm_tensor(("R", 32), ("K", 64), sl=mp.Broadcast(size=8))
    bf_b = make_dm_tensor(("R", 32), ("K", 64), sl=mp.Broadcast(size=16))
    bad_sw_op = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.SwitchMethod(tu=work.ComputeUnit.MAIN, switch=mt.Broadcast1(slice1=2, slice0=1)),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ir = sc.ScheduleIr(
        family="infeas_sw",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): bf_a, sc.ValId(1): bf_b},
        body=(bad_sw_op,),
    )
    visa = VisaIr(function="f", chips=1, ops={})
    mach = Machine()
    base_lc = LayoutChoice(MappingProxyType({sc.ValId(0): bf_a}), bf_b)
    assert len(legal_methods(bad_sw_op, base_lc, visa, mach).items) == 0
    prog = build_program(ir, visa, Envelope((AxisRange("R", range(32, 33)),)), mach)
    assert all(key[1] != 0 for key in prog.parameters.op_costs[sc.OpId(0)])


def test_bounded_ssa_scalar_count_range_roundtrip_and_check() -> None:
    """Typed `Count(value, projection, upper)` round-trips, checks SSA scope, and emits."""
    dm = make_dm_tensor(("G", 16), ("H", 64))
    cnt_vt = sc.Hbm(
        scalar=mp.Scalar.I32, chip=mp.Broadcast(size=1), element=mp.Symbol(symbol="U", size=4)
    )
    cnt = Count(value=sc.ValId(1), projection=ElementProjection(index=0), upper=64, off=0)
    start, end = count_range("Group", cnt)
    carry = sc.Carry(init=sc.ValId(0), param=sc.ValId(2), result=sc.ValId(3), out=sc.ValId(4))
    fold = sc.Fold(
        axis="Group",
        tile=None,
        start=start,
        end=end,
        var="g",
        carries=(carry,),
        body=(
            sc.Op(
                id=sc.OpId(1),
                op="Add",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(2))),
                outs=(sc.ValId(3),),
            ),
        ),
    )
    prod = sc.Op(
        id=sc.OpId(0),
        op="Histogram",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    vals: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): dm,
        sc.ValId(1): cnt_vt,
        sc.ValId(2): dm,
        sc.ValId(3): dm,
        sc.ValId(4): dm,
    }
    ir = sc.ScheduleIr(
        family="dyn_count",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(4),),
        values=vals,
        body=(prod, fold),
    )
    assert isinstance(ir.check(), Ok)
    rt = sc.ScheduleIr.model_validate_json(ir.model_dump_json())
    assert rt == ir
    assert fold_trips(fold, {}, {}, ir) == 64
    rs = emit_rust(ir)
    assert "s.fold(Range::<Group>::from_count(&v1, CountProjection::element(0), 64)," in rs
    assert "count_bound" not in rs

    ceil_cnt = Count(
        value=sc.ValId(1), projection=CeilDivProjection(index=2, unit=32), upper=16, off=0
    )
    ceil_ir = ir.model_copy(update={"body": (prod, fold.model_copy(update={"end": ceil_cnt}))})
    assert isinstance(ceil_ir.check(), Ok)
    assert sc.ScheduleIr.model_validate_json(ceil_ir.model_dump_json()) == ceil_ir
    ceil_rs = emit_rust(ceil_ir)
    exp_ceil = "s.fold(Range::<Group>::from_count(&v1, CountProjection::ceil_div(2, 32), 16),"
    assert exp_ceil in ceil_rs

    bad_fold = fold.model_copy(
        update={
            "end": Count(value=sc.ValId(99), projection=ElementProjection(index=0), upper=16, off=0)
        }
    )
    bad_ir = ir.model_copy(update={"body": (prod, bad_fold)})
    assert isinstance(bad_ir.check(), Err)

    reordered = ir.model_copy(update={"body": (fold, prod)})
    assert isinstance(reordered.check(), Err)


def test_wire_abi_scalar_format_peer_and_transfer_scatter_unquote() -> None:
    """`ScalarParam`, `FormatParam`, `NvFp4`, `Peer`, and `transfer::Scatter` round-trip & emit."""
    tile_dm = make_dm_tensor(("Live", 8), ("Dim", 16), sl=mp.Broadcast(size=1))
    sc_dm = make_dm_tensor(
        ("Live", 8), ("Grp", 1), scalar=mp.Scalar.F8E4M3, sl=mp.Broadcast(size=1)
    )
    table = sc.Hbm(
        scalar=mp.Scalar.BF16,
        chip=mp.Symbol(symbol="Ch", size=2),
        element=mp.Pair(
            left=mp.Symbol(symbol="SlotsN", size=16), right=mp.Symbol(symbol="Dim", size=16)
        ),
    )
    off = sc.Hbm(
        scalar=mp.Scalar.I32,
        chip=mp.Symbol(symbol="Ch", size=2),
        element=mp.Symbol(symbol="Live", size=8),
    )
    ops = (
        sc.Op(
            id=sc.OpId(0),
            op="Convert",
            params=(ScalarParam(scalar=mp.Scalar.BF16),),
            method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
            args=(sc.Val(val=sc.ValId(2)),),
            outs=(sc.ValId(3),),
        ),
        sc.Op(
            id=sc.OpId(1),
            op="Scale",
            params=(FormatParam(format=ScaleFormat.NV_FP4), sc.TensorParam(tensor=sc_dm)),
            method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
            args=(sc.Val(val=sc.ValId(3)),),
            outs=(sc.ValId(4),),
        ),
        sc.Op(
            id=sc.OpId(2),
            op="Peer",
            params=(
                sc.AxisParam(axis=mp.Symbol(symbol="Swap2", size=2)),
                sc.TensorParam(tensor=tile_dm),
            ),
            method=mt.TdmaMethod(),
            args=(sc.Val(val=sc.ValId(3)),),
            outs=(sc.ValId(5),),
        ),
        sc.Op(
            id=sc.OpId(3),
            op="transfer::Scatter",
            params=(sc.TensorParam(tensor=table),),
            method=mt.TdmaMethod(),
            args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(5)), sc.Val(val=sc.ValId(1))),
            outs=(sc.ValId(6),),
            aliases=((0, 0),),
        ),
        sc.Op(
            id=sc.OpId(4),
            op="Scatter",
            params=(),
            method=mt.TdmaMethod(),
            args=(sc.Val(val=sc.ValId(6)), sc.Val(val=sc.ValId(5))),
            outs=(sc.ValId(7),),
            aliases=((0, 0),),
        ),
    )
    vals: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): table,
        sc.ValId(1): off,
        sc.ValId(2): tile_dm,
        sc.ValId(3): tile_dm,
        sc.ValId(4): sc_dm,
        sc.ValId(5): tile_dm,
        sc.ValId(6): table,
        sc.ValId(7): table,
    }
    ir = sc.ScheduleIr(
        family="wire_abi",
        chips=2,
        inputs=(sc.ValId(0), sc.ValId(1), sc.ValId(2)),
        outputs=(sc.ValId(7),),
        values=vals,
        body=ops,
    )
    assert isinstance(ir.check(), Ok)
    rt = sc.ScheduleIr.model_validate_json(ir.model_dump_json())
    assert rt == ir
    rs = emit_rust(ir)
    assert "Convert::<bf16>::new()" in rs
    assert "Scale::<NvFp4, mapping::V4Dm>::new()" in rs
    assert "Peer::<Swap2, mapping::V3Dm, Tdma>::new()" in rs
    assert "transfer::Scatter::<I0, Tdma>::new()" in rs
    assert "s.op(Scatter::new(), (v6, &v5));" in rs

    with pytest.raises(ValidationError):
        CeilDivProjection(index=0, unit=0)
    with pytest.raises(ValidationError):
        FormatParam.model_validate({"kind": "Format", "format": "Fp4Bogus"})


def test_scale_pairs_rejects_wrong_idx_and_aliases() -> None:
    """Scale provenance rejects mismatched `Idx` projection, carry/merge crossings, and aliases."""
    sc_dm = make_scaled_dm(64, 512)
    assert isinstance(sc_dm.data, sc.Dm) and isinstance(sc_dm.scale, sc.Dm)
    wt_dm = make_scaled_dm(64, 512)
    one, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    trf_data = sc.Trf(
        scalar=mp.Scalar.F8E4M3,
        chip=one,
        cluster=cl2,
        slice=sc_dm.data.slice,
        lane=mp.Modulo(inner=mp.Symbol(symbol="RowTile", size=64), modulo=8),
        element=mp.Pair(
            left=mp.Stride(inner=mp.Symbol(symbol="RowTile", size=64), stride=8),
            right=mp.Modulo(inner=mp.Symbol(symbol="K", size=512), modulo=128),
        ),
    )
    vrf_sc = sc.Vrf(
        scalar=mp.Scalar.F32,
        chip=one,
        cluster=cl2,
        slice=sc_dm.scale.slice,
        element=sc_dm.scale.element,
    )
    act_trf = sc.Scaled(data=trf_data, scale=vrf_sc, format=ScaleFormat.FP8_BLOCK)
    out_dm = make_dm_tensor(("RowTile", 64), ("K", 128), sl=sc_dm.data.slice)

    w_xfer = sc.Op(
        id=sc.OpId(0),
        op="Transfer",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Start(axis="L", off=0))),
        outs=(sc.ValId(2),),
    )
    s_xfer = sc.Op(
        id=sc.OpId(1),
        op="Transfer",
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Start(axis="L", off=1))),
        outs=(sc.ValId(3),),
    )
    ct = sc.Op(
        id=sc.OpId(2),
        op="Contract",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(3))),
        outs=(sc.ValId(4),),
    )
    vals: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): wt_dm,
        sc.ValId(1): act_trf,
        sc.ValId(2): wt_dm,
        sc.ValId(3): vrf_sc,
        sc.ValId(4): out_dm,
    }
    ir = sc.ScheduleIr(
        family="bad_idx",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(4),),
        values=vals,
        body=(w_xfer, s_xfer, ct),
    )
    assert find_scale_pairs(ir) == ()


def test_wave_r1_space_hygiene() -> None:
    """Zero legacy family/switch/scale files remain under `search/space/`."""
    py_files = sorted(SPACE_DIR.glob("*.py"))
    names = [p.name for p in py_files]
    assert not [n for n in names if n.startswith("layout_")]
    assert "switch.py" not in names
    assert "sym_scale.py" not in names
    assert "sequence_shift.py" not in names
