"""TDD tests for Wave 2 T4b: forward Derivation replay, tuple elision, and 4-method unquote_ssa."""

from __future__ import annotations

from dataclasses import replace

from furiosa_opt_scheduler.ir import mapping, visa
from furiosa_opt_scheduler.ir import schedule as sc
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.mapping import Broadcast, Pair, Scalar, Stride, Symbol
from furiosa_opt_scheduler.ir.schedule import (
    BranchStep,
    CarryEdge,
    DirectMethod,
    Dma,
    Each,
    End,
    FoldStep,
    Index,
    IndexRef,
    IteratorKind,
    Loop,
    MergeEdge,
    Operand,
    OpRole,
    OpStep,
    Run,
    ScaledTensor,
    ScheduleIr,
    SsaSchedule,
    SsaTensor,
    Start,
    StepId,
    TdmaMethod,
    TensorRef,
    Tu,
    ValId,
)
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor, HbmTensor
from furiosa_opt_scheduler.ir.schedule.unquote_ssa import unquote_ssa
from furiosa_opt_scheduler.machine import Duration, Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import Bounded, Optimal, certify, solve
from furiosa_opt_scheduler.search.certificate import RegimeProof
from furiosa_opt_scheduler.search.program import AxisRange, Envelope
from furiosa_opt_scheduler.search.scope import check_scope

ONE = Broadcast(size=1)
READ = wk.HbmDirection.READ
WRITE = wk.HbmDirection.WRITE
PAR = IteratorKind.PARALLEL
BUDGET = Duration.parse("3s")


def dm_tensor(name: str, elems: int, scalar: Scalar = Scalar.BF16) -> DmTensor:
    """Builds a minimal single-slice `DmTensor` fixture."""
    return DmTensor(
        name=name,
        scalar=scalar,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=Broadcast(size=elems),
    )


def hbm_tensor(name: str, elems: int, scalar: Scalar = Scalar.BF16) -> HbmTensor:
    """Builds a minimal `HbmTensor` fixture."""
    return HbmTensor(name=name, scalar=scalar, chip=ONE, element=Broadcast(size=elems))


def test_solve_emits_replayable_derivation_and_certify_rejects_tampering() -> None:
    """`solve()` emits non-empty `RegimeProof.derivation`; `certify()` rejects tampered proofs."""
    pos = (Index(var="l"),)
    r_w = Run(
        bind="w",
        op="Load",
        named="lw",
        position=pos,
        operands=(),
        output="w",
        dma=Dma.TENSOR,
    )
    r_mm = Run(
        bind="y",
        op="Contract",
        named="mm",
        position=pos,
        operands=(Operand(name="x"), Operand(name="w")),
        output="y",
        tu=Tu.MAIN,
    )
    loop = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="x",
        init="x",
        bind="out",
        result="y",
        body=(r_w, r_mm),
    )
    sched = ScheduleIr(
        family="unit::deriv_pipe",
        chips=1,
        counts=(("Layer", "layers", 4),),
        tensors=(dm_tensor("x", 4096), dm_tensor("w", 4096), dm_tensor("y", 4096)),
        body=(loop,),
    )
    v_ir = visa.VisaIr(
        "deriv_pipe",
        1,
        wk.Graph(
            (
                wk.Hbm("lw", 40 << 20, 256, READ, wk.Engine.TDMA),
                wk.Dpe("mm", 2 * 10**10, Scalar.F8E4M3, wk.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    machine = Machine()
    env = Envelope(())
    out = solve(sched, v_ir, env, machine, BUDGET)
    assert isinstance(out, Optimal | Bounded)
    reg = out.certificate.regimes[0]
    assert isinstance(reg, RegimeProof)
    assert reg.derivation, "solve() must record a non-empty typed Derivation for shifted loop"

    replayed = rw.replay(sched, reg.derivation, machine)
    assert replayed == Ok(out.schedule)
    assert isinstance(certify(out, sched, v_ir, env, machine), Ok)

    # Tampered emitted schedule must be rejected by certify()
    tampered_body = out.schedule.body[:-1] if len(out.schedule.body) > 1 else ()
    bad_emitted = replace(out, schedule=out.schedule.model_copy(update={"body": tampered_body}))
    assert isinstance(certify(bad_emitted, sched, v_ir, env, machine), Err)

    # Tampered derivation (empty derivation) must be rejected by certify()
    bad_reg_empty = replace(reg, derivation=())
    bad_cert_empty = replace(out.certificate, regimes=(bad_reg_empty,))
    bad_out_empty = replace(out, certificate=bad_cert_empty)
    assert isinstance(certify(bad_out_empty, sched, v_ir, env, machine), Err)

    # Tampered derivation (wrong rule / bogus shift) must be rejected by certify()
    bad_reg_rule = replace(reg, derivation=(rw.ModuloShift(bind="w", offset=2),))
    bad_cert_rule = replace(out.certificate, regimes=(bad_reg_rule,))
    bad_out_rule = replace(out, certificate=bad_cert_rule)
    assert isinstance(certify(bad_out_rule, sched, v_ir, env, machine), Err)


def test_three_tuple_carry_zero_one_trip_elision_zero_unbound_vars() -> None:
    """3-tuple `Carry::zero()` 1-trip loop and 3-tuple non-zero `Elide` leave zero unbound vars."""
    pos = (Index(var="t"),)
    ar = (("Row", PAR),)
    r_q = Run(
        bind="q_next",
        op="StoreQ",
        named="sq",
        position=pos,
        operands=(Operand(name="x"), Operand(name="q_acc")),
        output="q_next",
        role=OpRole.STORE,
        axes=ar,
        dma=Dma.TENSOR,
    )
    r_k = Run(
        bind="k_next",
        op="StoreK",
        named="sk",
        position=pos,
        operands=(Operand(name="x"), Operand(name="k_acc")),
        output="k_next",
        role=OpRole.STORE,
        axes=ar,
        dma=Dma.TENSOR,
    )
    r_v = Run(
        bind="v_next",
        op="StoreV",
        named="sv",
        position=pos,
        operands=(Operand(name="x"), Operand(name="v_acc")),
        output="v_next",
        role=OpRole.STORE,
        axes=ar,
        dma=Dma.TENSOR,
    )
    r_use = Run(
        bind="final_y",
        op="Combine",
        named="cmb",
        position=(),
        operands=(Operand(name="q_out"), Operand(name="k_out"), Operand(name="v_out")),
        output="final_y",
        tu=Tu.MAIN,
    )
    loop_zero = Each(
        axis="Row",
        tile=32,
        count="rows",
        var="t",
        carry="(q_acc, k_acc, v_acc)",
        init="(Carry::zero(), Carry::zero(), Carry::zero())",
        bind="(q_out, k_out, v_out)",
        result="(q_next, k_next, v_next)",
        body=(r_q, r_k, r_v),
    )
    sched_zero = ScheduleIr(
        family="unit::tuple_zero_elide",
        chips=1,
        counts=(("Row", "rows", 32),),
        tensors=(
            hbm_tensor("x", 4096),
            hbm_tensor("q_next", 4096),
            hbm_tensor("k_next", 4096),
            hbm_tensor("v_next", 4096),
            dm_tensor("final_y", 4096),
        ),
        body=(loop_zero, r_use),
    )
    v_ir = visa.VisaIr(
        "tuple_zero_elide",
        1,
        wk.Graph(
            (
                wk.Hbm("sq", 4096, 256, WRITE, wk.Engine.TDMA),
                wk.Hbm("sk", 4096, 256, WRITE, wk.Engine.TDMA),
                wk.Hbm("sv", 4096, 256, WRITE, wk.Engine.TDMA),
                wk.Ve("cmb", 10**6, 1, wk.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(1, 33)),))
    machine = Machine()
    out = solve(sched_zero, v_ir, env, machine, BUDGET)
    assert isinstance(out, Optimal | Bounded)
    assert not check_scope(out.schedule, sched_zero).items
    assert isinstance(certify(out, sched_zero, v_ir, env, machine), Ok)

    # Direct `Elide` on both 3-tuple Carry::zero and 3-tuple real carries leaves zero unbound vars
    elided_zero = rw.apply(sched_zero, rw.Elide("Row"), machine)
    assert isinstance(elided_zero, Ok)
    assert not check_scope(elided_zero.value, sched_zero).items

    loop_real = loop_zero.model_copy(update={"init": "(q_in, k_in, v_in)"})
    sched_real = sched_zero.model_copy(
        update={
            "tensors": (
                *sched_zero.tensors,
                hbm_tensor("q_in", 4096),
                hbm_tensor("k_in", 4096),
                hbm_tensor("v_in", 4096),
            ),
            "body": (loop_real, r_use),
        }
    )
    elided_real = rw.apply(sched_real, rw.Elide("Row"), machine)
    assert isinstance(elided_real, Ok)
    assert not check_scope(elided_real.value, sched_real).items
    runs_after = [s for s in elided_real.value.body if isinstance(s, Run)]
    assert [r.bind for r in runs_after] == ["q_next", "k_next", "v_next", "final_y"]
    assert tuple(o.name for o in runs_after[0].operands) == ("x", "q_in")
    assert tuple(o.name for o in runs_after[3].operands) == ("q_next", "k_next", "v_next")


def test_unquote_ssa_emits_clean_four_method_sequencer_rust() -> None:
    """`unquote_ssa` emits `s.empty`/`s.op`/`s.fold`/`s.branch` with `Handle<S, T>` and `Range`."""
    cl, sl = Broadcast(size=2), Broadcast(size=8)
    row = Symbol(symbol="Row", size=64)
    hidden = Symbol(symbol="Hidden", size=128)
    tensors: dict[ValId, SsaTensor] = {
        ValId(0): HbmTensor(name="x_hbm", scalar=Scalar.BF16, chip=ONE, element=row),
        ValId(1): ScaledTensor(
            name="w_fp8",
            data=HbmTensor(
                name="w_fp8_data",
                scalar=Scalar.F8E4M3,
                chip=ONE,
                element=Pair(left=row, right=hidden),
            ),
            scale=HbmTensor(
                name="w_fp8_scale",
                scalar=Scalar.BF16,
                chip=ONE,
                element=Stride(inner=hidden, stride=16),
            ),
        ),
        ValId(2): DmTensor(
            name="acc_zero", scalar=Scalar.BF16, chip=ONE, cluster=cl, slice=sl, element=row
        ),
        ValId(3): DmTensor(
            name="acc_param", scalar=Scalar.BF16, chip=ONE, cluster=cl, slice=sl, element=row
        ),
        ValId(4): DmTensor(
            name="x_dm", scalar=Scalar.BF16, chip=ONE, cluster=cl, slice=sl, element=row
        ),
        ValId(5): DmTensor(
            name="acc_next", scalar=Scalar.BF16, chip=ONE, cluster=cl, slice=sl, element=row
        ),
        ValId(6): DmTensor(
            name="acc_out", scalar=Scalar.BF16, chip=ONE, cluster=cl, slice=sl, element=row
        ),
        ValId(7): DmTensor(
            name="fast_out", scalar=Scalar.BF16, chip=ONE, cluster=cl, slice=sl, element=row
        ),
        ValId(8): DmTensor(
            name="merged_out", scalar=Scalar.BF16, chip=ONE, cluster=cl, slice=sl, element=row
        ),
    }
    peeled_fold = FoldStep(
        axis="Layer",
        tile=None,
        start=Start(axis="Layer", off=0),
        end=End(axis="Layer", off=-1),
        var="l",
        carries=(CarryEdge(init=ValId(2), param=ValId(3), result=ValId(5), out=ValId(6)),),
        body=(
            OpStep(
                id=StepId(0),
                op="Load",
                const_args=(("Tile", "16"),),
                method=TdmaMethod(),
                args=(TensorRef(val=ValId(0)), IndexRef(index=Loop(var="l", off=0))),
                outs=(ValId(4),),
            ),
            OpStep(
                id=StepId(1),
                op="Linear",
                const_args=(("K", "128"),),
                method=DirectMethod(tu=Tu.MAIN),
                args=(
                    TensorRef(val=ValId(4)),
                    TensorRef(val=ValId(1)),
                    TensorRef(val=ValId(3)),
                    IndexRef(index=Loop(var="l", off=1)),
                ),
                outs=(ValId(5),),
            ),
        ),
    )
    tiled_branch = BranchStep(
        axis="Row",
        threshold=32,
        inputs=(ValId(0), ValId(1)),
        merges=(MergeEdge(then_val=ValId(7), else_val=ValId(6), out=ValId(8)),),
        then_body=(
            OpStep(
                id=StepId(2),
                op="FastLinear",
                method=DirectMethod(tu=Tu.SUB),
                args=(
                    TensorRef(val=ValId(0)),
                    TensorRef(val=ValId(1)),
                    IndexRef(index=Start(axis="Row", off=0)),
                ),
                outs=(ValId(7),),
            ),
        ),
        else_body=(peeled_fold,),
    )
    ssa = SsaSchedule(
        family="block",
        chips=1,
        inputs=(ValId(0), ValId(1)),
        outputs=(ValId(8),),
        tensors=tensors,
        body=(tiled_branch,),
    )
    src = unquote_ssa(ssa)
    assert "use crate::models::block::*;" in src
    assert "use crate::ops::prelude::*;" in src
    assert "use crate::schedule::prelude::*;" in src
    assert "pub fn forward<S: Sequencer, I0, I1>(" in src
    assert "Handle<S, I0>" in src and "Handle<S, mapping::" in src
    assert "I0: TensorDesc," in src and "I1: TensorDesc," in src
    assert "Range<Row>" in src and "Range<Layer>" in src
    assert "s.empty::<mapping::" in src
    assert "s.op(Load::<16>::new()," in src
    assert "s.op(Linear::<128>::new()," in src
    assert "s.op(FastLinear::new()," in src
    assert "s.fold::<Layer, _>(layers.start..layers.end - 1," in src
    assert "s.branch::<Row, _>(" in src
    assert "(&x_hbm, l)" in src
    assert "l + 1" in src
    assert "rows.start" in src
    for banned in ("ValidCount", "First", "Last", "At::<", "BranchReason", "_ops::", "S::Handle"):
        assert banned not in src, f"legacy symbol {banned!r} leaked into unquote_ssa output"
    assert isinstance(sc.unquote_ssa, type(unquote_ssa))
    assert mapping.Scalar.BF16 == Scalar.BF16
