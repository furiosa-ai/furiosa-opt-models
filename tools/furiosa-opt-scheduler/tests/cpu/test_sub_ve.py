"""RED-to-GREEN TDD tests for `Add<Direct<Sub>>` offload and `Sub` VE pricing."""

from __future__ import annotations

from types import MappingProxyType

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.unquote import emit_rust
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.machine import Compiler, Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.space.method import legal_methods
from furiosa_opt_scheduler.search.space.tensor import LayoutChoice


def test_add_exposes_direct_sub_method_and_unquotes_verbatim() -> None:
    """`Add` exposes `Direct(Main|Sub)`, routes cleanly, and emits `Add::<Direct<Sub>>`."""
    mach = Machine()
    chip, cl2 = mp.Broadcast(size=1), mp.Broadcast(size=2)
    rt, hid = mp.Symbol(symbol="RowTile", size=64), mp.Symbol(symbol="Hidden", size=4096)
    dm = sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=chip,
        cluster=cl2,
        slice=mp.Stride(inner=hid, stride=16),
        element=mp.Pair(left=rt, right=mp.Modulo(inner=hid, modulo=16)),
    )
    op = sc.Op(
        id=sc.OpId(0),
        op="Add",
        params=(),
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    ir = sc.ScheduleIr(
        family="sub_add",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): dm, sc.ValId(1): dm, sc.ValId(2): dm},
        body=(op,),
    )
    ve_it = work.Ve(
        "op:0", 64 * 4096, 1, work.ComputeUnit.MAIN, dtype=mp.Scalar.BF16, slice_ops=1024
    )
    visa = VisaIr(function="sub_add", chips=1, ops={sc.OpId(0): OpWork(items=(ve_it,))})
    base = LayoutChoice(MappingProxyType({sc.ValId(0): dm, sc.ValId(1): dm}), dm)

    meths = legal_methods(op, base, visa, mach).items
    assert mt.DirectMethod(tu=work.ComputeUnit.MAIN) in meths
    assert mt.DirectMethod(tu=work.ComputeUnit.SUB) in meths

    routed = rw.apply(ir, rw.Route(op.id, mt.DirectMethod(tu=work.ComputeUnit.SUB)), mach)
    assert isinstance(routed, Ok)
    assert isinstance(routed.value.check(), Ok)
    rust = emit_rust(routed.value)
    assert "Add::<Direct<Sub>>::default()" in rust

    d_main = duration(ve_it, MemoryContention.UNCONTENDED, mach, Compiler.rngd())
    ve_sub = work.Ve(
        "op:0", 64 * 4096, 1, work.ComputeUnit.SUB, dtype=mp.Scalar.BF16, slice_ops=1024
    )
    d_sub = duration(ve_sub, MemoryContention.UNCONTENDED, mach, Compiler.rngd())
    assert d_sub.midpoint.microseconds > d_main.midpoint.microseconds
