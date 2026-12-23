"""RED-to-GREEN TDD tests for `Shape.launch` pricing in `price_op` and `max_code_ops` budget."""

from __future__ import annotations

from types import MappingProxyType

from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule.rewrite.common import collect_ops
from furiosa_opt_scheduler.ir.visa import control as vc
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine
from furiosa_opt_scheduler.search.certificate import LeafProof, PartitionSolved, Target
from furiosa_opt_scheduler.search.program.price import TilePriceCtx, price_op
from furiosa_opt_scheduler.search.solver.partition import partition
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.tensor import LayoutChoice


def test_price_op_evaluates_dynamic_visa_control_with_shape_launch() -> None:
    """`price_op` evaluates `ow.control` via `Shape.launch` instead of static `Row / cap` scale."""
    mach, comp = Machine(), Compiler.rngd()
    chip = mp.Broadcast(size=1)
    reach = mp.Symbol(symbol="Reach", size=1024)
    head = mp.Symbol(symbol="Head", size=128)
    hbm = sc.Hbm(scalar=mp.Scalar.BF16, chip=chip, element=mp.Pair(left=reach, right=head))
    op = sc.Op(
        id=sc.OpId(0),
        op="PagedAttend",
        params=(),
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    leaf = work.Dpe(
        "op:0",
        268435456,
        mp.Scalar.BF16,
        work.ComputeUnit.MAIN,
        axes=("Cache", "Head", "Rows"),
    )
    ctrl: vc.Body = (
        vc.Read(var=0, tensor=10, index=vc.Const(0), limit=16),
        vc.Loop(var=1, begin=0, end=16, extent=vc.Var(0), body=(leaf,)),
    )
    visa = VisaIr(
        function="dyn_attn",
        chips=1,
        digest="abc",
        ops={sc.OpId(0): OpWork(items=(leaf,), control=ctrl)},
    )
    lc = LayoutChoice(MappingProxyType({sc.ValId(0): hbm}), hbm)

    sh_no_ln = Shape((("Row", 1), ("Context", 1024)))
    d_no_ln = price_op(op, lc, op.method, visa, TilePriceCtx(0, 0, "", 1, sh_no_ln, mach, comp))

    ln_8 = vc.Launch(digest="abc", inputs=(vc.Input(10, (8,)),))
    env = Envelope(
        (AxisRange("Row", range(1, 2)), AxisRange("Context", range(1024, 1025))),
        launches=(((("Row", 1), ("Context", 1024)), ln_8),),
    )
    corner = env.corners()[0]
    assert corner.launch == ln_8
    d_bound = price_op(op, lc, op.method, visa, TilePriceCtx(0, 0, "", 1, corner, mach, comp))
    assert d_bound.duration.midpoint.microseconds > d_no_ln.duration.midpoint.microseconds * 5.0


def test_partition_respects_compiler_max_code_ops_budget() -> None:
    """`partition` keeps total emitted static ops within `Compiler.max_code_ops`."""
    mach = Machine()
    chip, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    cap_sym = mp.Symbol(symbol="RowCap", size=1024)
    rt = mp.Symbol(symbol="RowTile", size=64)
    hid = mp.Symbol(symbol="Hidden", size=4096)
    hbm = sc.Hbm(scalar=mp.Scalar.BF16, chip=chip, element=mp.Pair(left=cap_sym, right=hid))
    dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=chip,
        cluster=cl2,
        slice=mp.Stride(inner=hid, stride=16),
        element=mp.Pair(left=rt, right=mp.Modulo(inner=hid, modulo=16)),
    )
    loop_t = sc.Idx(index=sc.Loop(var="t"))
    carry = sc.Carry(init=sc.ValId(1), param=sc.ValId(2), result=sc.ValId(5), out=sc.ValId(6))
    fold = sc.Fold(
        axis="Row",
        tile=64,
        var="t",
        start=sc.Start(axis="Row"),
        end=sc.End(axis="Row"),
        carries=(carry,),
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Transfer",
                params=(sc.TensorParam(tensor=dm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(0)), loop_t),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="Add",
                params=(),
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(3)), sc.Val(val=sc.ValId(3))),
                outs=(sc.ValId(4),),
            ),
            sc.Op(
                id=sc.OpId(2),
                op="Transfer",
                params=(sc.TensorParam(tensor=hbm),),
                method=mt.TdmaMethod(),
                args=(sc.Val(val=sc.ValId(2)), loop_t, sc.Val(val=sc.ValId(4))),
                outs=(sc.ValId(5),),
                aliases=((0, 0),),
            ),
        ),
    )
    ir = sc.ScheduleIr(
        family="code_budget",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(6),),
        values={
            sc.ValId(0): hbm,
            sc.ValId(1): hbm,
            sc.ValId(2): hbm,
            sc.ValId(3): dm,
            sc.ValId(4): dm,
            sc.ValId(5): hbm,
            sc.ValId(6): hbm,
        },
        body=(sc.Empty(out=sc.ValId(1)), fold),
    )
    ve = work.Ve("op:1", 64 * 4096, 1, work.ComputeUnit.MAIN, dtype=mp.Scalar.BF16, slice_ops=1024)
    visa = VisaIr(function="code_budget", chips=1, ops={sc.OpId(1): OpWork(items=(ve,))})
    comp = Compiler(rev="tight", enforce_ppn=True, max_code_ops=6)
    env = Envelope((AxisRange("Row", range(1, 1025)),))
    res = partition(ir, visa, env, Target(mach, comp), Duration(2_000_000))
    assert isinstance(res, PartitionSolved)
    assert isinstance(res.proof, LeafProof)
    assert len(collect_ops(res.schedule.body)) <= 6
