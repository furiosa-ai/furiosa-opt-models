"""Soundness gates for non-causal Flash::FixedBase attention and multi-chip SP placement."""

from __future__ import annotations

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.method_emit import op_context_and_quant, op_transfer
from furiosa_opt_scheduler.search.codegen.schedule_verify import verify_schedule_ir
from furiosa_opt_scheduler.search.space.attend import attend_candidates
from furiosa_opt_scheduler.search.space.ops import populate_all


def make_flash_program(
    rows: int, ctx: int, heads: int, head_dim: int, *, causal: bool = False, fixed_base: bool = True
) -> Program:
    qd = heads * head_dim
    macs = (1 if causal else 2) * rows * qd * ctx
    ts = {
        0: TensorSpec(
            0,
            "q",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": rows, "Heads": heads, "Head": head_dim}),
            rows * qd * 2,
        ),
        1: TensorSpec(
            1,
            "k",
            Space.HBM,
            "bf16",
            FrozenMapping({"Keys": ctx, "Heads": heads, "Head": head_dim}),
            ctx * qd * 2,
        ),
        2: TensorSpec(
            2,
            "v",
            Space.HBM,
            "bf16",
            FrozenMapping({"Keys": ctx, "Heads": heads, "Head": head_dim}),
            ctx * qd * 2,
        ),
        3: TensorSpec(
            3,
            "o",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": rows, "Heads": heads, "Head": head_dim}),
            rows * qd * 2,
            macs=macs,
        ),
    }
    op = Op(
        "attend",
        "attend",
        OpRole.ATTEND,
        (0, 1, 2),
        (3,),
        attrs=FrozenMapping(
            {
                "ctx": ctx,
                "kv_heads": heads,
                "head_dim": head_dim,
                "causal": causal,
                "allow_fixed_base": fixed_base,
            }
        ),
    )
    return Program("flash_1c", (0, 1, 2), (3,), (op,), FrozenMapping(ts), chips_hint=1)


def make_sp4_diffusion_block(*, attr_key: str = "parallel", attr_val: str = "sp") -> Program:
    """Build a 12-op 4-chip sequence-parallel diffusion block with per-chip SP4 dimensions."""
    local_rows, live_keys, width, attended_local, expanded = 9472, 37787, 5376, 1792, 14336
    joined_rows = local_rows * 4
    vid = 0
    ts: dict[int, TensorSpec] = {}
    ops: list[Op] = []

    def add_tensor(
        name: str,
        axes: dict[str, int],
        *,
        wb: int = 0,
        sh: ContractionShape | None = None,
        macs: int = 0,
    ) -> int:
        nonlocal vid
        v = vid
        vid += 1
        elems = 1
        for d in axes.values():
            elems *= d
        ts[v] = TensorSpec(
            v,
            name,
            Space.HBM,
            "bf16",
            FrozenMapping(axes),
            elems * 2,
            weight_bytes=wb,
            contraction=sh,
            macs=macs,
        )
        return v

    def add_op(
        name: str,
        op_type: str,
        role: OpRole,
        ins: tuple[int, ...],
        out_name: str,
        out_axes: dict[str, int],
        *,
        wb: int = 0,
        sh: ContractionShape | None = None,
        attrs: dict[str, object] | None = None,
        macs: int = 0,
    ) -> int:
        ov = add_tensor(out_name, out_axes, wb=wb, sh=sh, macs=macs)
        merged: dict[str, object] = {attr_key: attr_val, **(attrs or {})}
        ops.append(Op(name, op_type, role, ins, (ov,), False, sh, FrozenMapping(merged)))
        return ov

    x0 = add_tensor("input", {"Rows": local_rows, "Width": width})
    mods = add_op(
        "modulation",
        "matmul",
        OpRole.PROJ,
        (x0,),
        "modulation",
        {"Slots": 6, "Width": width},
        wb=width * 6 * width * 2,
        sh=ContractionShape(1, width, 6 * width, sharded=False),
    )
    n1 = add_op(
        "norm1", "layernorm", OpRole.NORM, (x0, mods), "norm1", {"Rows": local_rows, "Width": width}
    )
    qkv = add_op(
        "qkv_proj",
        "matmul",
        OpRole.PROJ,
        (n1,),
        "qkv_proj_out",
        {"Rows": joined_rows, "Width": 3 * attended_local},
        wb=width * 3 * attended_local * 2,
        sh=ContractionShape(joined_rows, width, 3 * attended_local, sharded=True),
    )
    pk = add_op(
        "rotary_pack",
        "rotary",
        OpRole.NORM,
        (qkv,),
        "rotary_pack",
        {"Rows": joined_rows, "Attended": attended_local},
    )
    att = add_op(
        "attend",
        "attend",
        OpRole.ATTEND,
        (pk,),
        "attend",
        {"Rows": joined_rows, "Attended": attended_local},
        attrs={"ctx": live_keys, "kv_heads": 14, "head_dim": 128},
        macs=2 * joined_rows * attended_local * live_keys,
    )
    outp = add_op(
        "out_proj",
        "matmul",
        OpRole.PROJ,
        (att,),
        "out_proj_out",
        {"Rows": local_rows, "Width": width},
        wb=attended_local * 4 * width * 2,
        sh=ContractionShape(local_rows, attended_local * 4, width, sharded=True),
    )
    r1 = add_op(
        "gated_add1",
        "add",
        OpRole.ADD,
        (x0, outp, mods),
        "gated_add1",
        {"Rows": local_rows, "Width": width},
    )
    n2 = add_op(
        "norm2", "layernorm", OpRole.NORM, (r1, mods), "norm2", {"Rows": local_rows, "Width": width}
    )
    fc1 = add_op(
        "fc1",
        "matmul",
        OpRole.PROJ,
        (n2,),
        "fc1_out",
        {"Rows": local_rows, "Width": 2 * expanded},
        wb=width * 2 * expanded * 2,
        sh=ContractionShape(local_rows, width, 2 * expanded, sharded=False),
    )
    act = add_op(
        "act",
        "swiglu",
        OpRole.ACT,
        (fc1,),
        "act",
        {"Rows": local_rows, "Expanded": expanded},
    )
    fc2 = add_op(
        "fc2",
        "matmul",
        OpRole.PROJ,
        (act,),
        "fc2_out",
        {"Rows": local_rows, "Width": width},
        wb=expanded * width * 2,
        sh=ContractionShape(local_rows, expanded, width, sharded=False),
    )
    r2 = add_op(
        "gated_add2",
        "add",
        OpRole.ADD,
        (r1, fc2, mods),
        "gated_add2",
        {"Rows": local_rows, "Width": width},
    )
    return Program("sp4_diffusion_blk", (x0,), (r2,), tuple(ops), FrozenMapping(ts), chips_hint=4)


def test_flash_fixed_base_sound_lb_and_beats_single_pass() -> None:
    """1-chip non-causal Flash::FixedBase stays sound <= 4883.97 us and beats SinglePass."""
    m = Machine(chips=1)
    rows, ctx, heads, hd = 4096, 37787, 14, 128
    macs = 2 * rows * (heads * hd) * ctx
    tu_floor = laws.mac(m, macs // 2, tu_cmds=1) + laws.mac(m, macs - macs // 2, tu_cmds=1)

    prog_fb = make_flash_program(rows, ctx, heads, hd, causal=False, fixed_base=True)
    prog_sp = make_flash_program(rows, ctx, heads, hd, causal=False, fixed_base=False)
    sol_fb = fos.solve(prog_fb, fos.SearchSpec(machine=m, chips=1))
    iv_fb = fos.prove_interval_bounds(prog_fb, sol_fb, m)
    sol_sp = fos.solve(prog_sp, fos.SearchSpec(machine=m, chips=1))

    assert sol_fb.verdict.verified and iv_fb.verified and sol_sp.verdict.verified
    assert sol_fb.chosen["attend"].startswith("attend_fixed_base_")
    assert tu_floor <= sol_fb.lower_bound_us <= 4883.97
    assert iv_fb.l_phys_us <= 4883.97 <= iv_fb.u_phys_us
    assert sol_fb.lower_bound_us < sol_sp.lower_bound_us


def test_causal_and_decode_attention_keep_running_max_only() -> None:
    """Causal prefill and small-batch decode never emit fixed_base candidates."""
    m = Machine(chips=1)
    for rows, ctx, causal in ((4096, 4096, True), (16, 4096, False)):
        prog = make_flash_program(rows, ctx, 14, 128, causal=causal, fixed_base=True)
        op = prog.all_ops()[0]
        cands = attend_candidates(op, prog, m)
        assert not any(c.name.startswith("attend_fixed_base_") for c in cands)


def test_sp4_diffusion_block_sound_without_phantom_tp_bridges() -> None:
    """4-chip SP4 block stays chip-local with zero phantom TP bridges and Transfer::Tdma."""
    m4 = Machine(chips=4)
    for attr_key, attr_val in (("parallel", "sp"), ("sharding", "sp")):
        prog = make_sp4_diffusion_block(attr_key=attr_key, attr_val=attr_val)
        spec = fos.SearchSpec(
            machine=m4, chips=4, max_plans=200, max_expansions=800, time_limit_s=2.0
        )
        sol = fos.solve(prog, spec)
        iv = fos.prove_interval_bounds(prog, sol, m4)
        assert sol.verdict.verified and iv.verified
        assert sol.lower_bound_us / 1e3 <= 86.866
        assert iv.l_phys_us / 1e3 <= 86.866

        pack = populate_all(prog, m4, chips=4)
        for op in prog.all_ops():
            cand = next(c for c in pack.raw[op.name] if c.name == sol.chosen[op.name])
            assert not any(ic.chip for ic in cand.in_cuts), f"phantom in chip cut on {op.name}"
            assert not any(oc.chip for oc in cand.out_cuts), f"phantom out chip cut on {op.name}"
            assert not any(s.engine == Engine.COLLECTIVE for s in cand.steps)

        fc2_op = next(o for o in prog.all_ops() if o.name == "fc2")
        fc2_c = next(c for c in pack.raw["fc2"] if c.name == sol.chosen["fc2"])
        fc2_m = op_context_and_quant(fc2_op, fc2_c)
        assert op_transfer(fc2_op, fc2_c, fc2_m.context) == "Tdma"

        ir_spec = fos.build_schedule_ir(prog, sol)
        assert verify_schedule_ir(ir_spec) == ()
        assert not any(getattr(st, "transfer", None) == "Pdma" for st in ir_spec.stmts)


def test_sp4_local_op_preserves_explicit_pcie_collective_mesh() -> None:
    """Explicit OpRole.PCIE ops inside an SP4 program still price full 4-chip PCIe collectives."""
    m4 = Machine(chips=4)
    x0 = TensorSpec(
        0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 9472, "Width": 5376}), 9472 * 5376 * 2
    )
    y1 = TensorSpec(
        1,
        "y",
        Space.HBM,
        "bf16",
        FrozenMapping({"Rows": 9472, "Width": 5376}),
        9472 * 5376 * 2,
        weight_bytes=5376 * 5376 * 2,
        contraction=ContractionShape(9472, 5376, 5376, sharded=False),
    )
    g2 = TensorSpec(
        2, "g", Space.HBM, "bf16", FrozenMapping({"Rows": 37888, "Width": 5376}), 37888 * 5376 * 2
    )
    ops = (
        Op(
            "fc",
            "matmul",
            OpRole.PROJ,
            (0,),
            (1,),
            False,
            ContractionShape(9472, 5376, 5376, sharded=False),
            FrozenMapping({"parallel": "sp"}),
        ),
        Op(
            "ag",
            "allgather",
            OpRole.PCIE,
            (1,),
            (2,),
            False,
            None,
            FrozenMapping({"collective": "all_gather"}),
        ),
    )
    prog = Program(
        "sp_with_pcie", (0,), (2,), ops, FrozenMapping({0: x0, 1: y1, 2: g2}), chips_hint=4
    )
    sol = fos.solve(prog, fos.SearchSpec(machine=m4, chips=4))
    assert sol.verdict.verified
    assert "_repl_" in sol.chosen["fc"]
    assert "tp4" in sol.chosen["ag"]
