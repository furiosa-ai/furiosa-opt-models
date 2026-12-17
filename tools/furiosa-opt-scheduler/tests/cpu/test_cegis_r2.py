"""TDD tests for Floor-First CEGIS Round 2: _next order, physics, TileLoad, inner shift, dedup."""

from __future__ import annotations

import json
from pathlib import Path

from furiosa_opt_scheduler import cost, search
from furiosa_opt_scheduler.ir import mapping, visa, work
from furiosa_opt_scheduler.ir import schedule as sc
from furiosa_opt_scheduler.ir.schedule import layout as ly
from furiosa_opt_scheduler.ir.schedule import lower as lw
from furiosa_opt_scheduler.machine import Duration, Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search import program as pg
from furiosa_opt_scheduler.search.solver import partition as part

ONE = mapping.Broadcast(size=1)
TWO = mapping.Broadcast(size=2)
BF16 = mapping.Scalar.BF16
FP8 = mapping.Scalar.F8E4M3
BUDGET = Duration.parse("5s")


def test_modulo_shift_next_unwraps_after_current_iteration_ops() -> None:
    """Wrapped `*_next` runs (`start < anti_dep`) order after current-iteration critical ops."""
    r_c49 = sc.Run(
        bind="c49",
        op="Contract",
        named="op:49",
        position=(),
        operands=(sc.Operand(name="w39"),),
        output="c49",
        tu=sc.Tu.MAIN,
    )
    r_w39_next = sc.Run(
        bind="w39_next",
        op="Transfer",
        named="op:39",
        position=(sc.Index(var="l", shift=1),),
        operands=(sc.Operand(name="gate_w"),),
        output="w39_next",
        dma=sc.Dma.TENSOR,
    )
    r_w40 = sc.Run(
        bind="w40",
        op="Transfer",
        named="op:40",
        position=(sc.Index(var="l"),),
        operands=(sc.Operand(name="up_w"),),
        output="w40",
        dma=sc.Dma.TENSOR,
    )
    r_c51 = sc.Run(
        bind="c51",
        op="Contract",
        named="op:51",
        position=(),
        operands=(sc.Operand(name="w40"),),
        output="c51",
        tu=sc.Tu.MAIN,
    )
    meta = {
        ("op:39", "w39"): lw.StepMeta(start=100, end=145, shift=1, period=1000),
        ("op:49", "c49"): lw.StepMeta(start=500, end=520, shift=0),
        ("op:40", "w40"): lw.StepMeta(start=520, end=565, shift=0),
        ("op:51", "c51"): lw.StepMeta(start=565, end=585, shift=0),
    }
    ordered = lw.order_steps(((r_c49,), (r_w39_next,), (r_w40,), (r_c51,)), meta)
    binds = [s.bind for s in ordered if isinstance(s, sc.Run)]
    assert binds.index("w40") < binds.index("w39_next")


def test_tu_pipeline_fusion_vau_physics_and_read_burst(tmp_path: Path) -> None:
    """Fused DPE+VE streams; pass-through Switch drops Ve; DRAM->SRAM keeps 32B burst."""
    doc = {
        "launches": [["f", {"chip": 1}]],
        "functions": {
            "f": {
                "body": [
                    {
                        "metadata": {"origin": "contract_op"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "is_main_context": True,
                                        "contraction_args": {
                                            "input_element_type": "Float8e4m3",
                                            "computation_shape": {
                                                "region": "Dm",
                                                "mappings": {
                                                    "Cluster": {"Broadcast": {"size": 2}},
                                                    "Partitioning": {"Broadcast": {"size": 256}},
                                                    "InSlice": {"Broadcast": {"size": 6_291_456}},
                                                },
                                            },
                                        },
                                        "ve_args": {
                                            "vau": {
                                                "input_shape": {
                                                    "shape": [
                                                        [
                                                            "Cluster",
                                                            [{"Axis": {"axis": {"size": 2}}}],
                                                        ],
                                                        [
                                                            "Partitioning",
                                                            [{"Axis": {"axis": {"size": 256}}}],
                                                        ],
                                                        [
                                                            "InSlice",
                                                            [{"Axis": {"axis": {"size": 49152}}}],
                                                        ],
                                                    ]
                                                },
                                                "float_cluster": [{"op": "MulF"}, {"op": "MulF"}],
                                            },
                                            "vru": {
                                                "nodes": [
                                                    {
                                                        "operands_per_branch": [
                                                            {"rhs": "AdjacentSlice"}
                                                        ]
                                                    }
                                                ]
                                            },
                                        },
                                        "output_element_type": "BFloat16",
                                    }
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "switch_op"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "is_main_context": True,
                                        "fetch_args": {
                                            "broadcast_kind": {
                                                "Broadcast1": {"slice1": 8, "slice0": 1}
                                            },
                                            "sram_input_element_type": "BFloat16",
                                            "sram_input_shape": {
                                                "region": "Dm",
                                                "mappings": {
                                                    "Cluster": {"Broadcast": {"size": 2}},
                                                    "Partitioning": {"Broadcast": {"size": 256}},
                                                    "InSlice": {"Broadcast": {"size": 1024}},
                                                },
                                            },
                                        },
                                        "ve_args": {},
                                        "output_element_type": "BFloat16",
                                    }
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "load_32b"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Sram",
                                        "input_element_type": "BFloat16",
                                        "output_element_type": "BFloat16",
                                        "input_shape": {
                                            "region": "Dram",
                                            "mappings": {
                                                "InSlice": {
                                                    "Pair": {
                                                        "left": {
                                                            "Symbol": {
                                                                "symbol": "RowCap",
                                                                "size": 1024,
                                                            }
                                                        },
                                                        "right": {
                                                            "Symbol": {
                                                                "symbol": "Hidden",
                                                                "size": 4096,
                                                            }
                                                        },
                                                    }
                                                }
                                            },
                                        },
                                        "output_shape": {
                                            "region": "Sram",
                                            "mappings": {
                                                "Cluster": {"Broadcast": {"size": 2}},
                                                "Partitioning": {
                                                    "Stride": {
                                                        "inner": {
                                                            "Symbol": {
                                                                "symbol": "Hidden",
                                                                "size": 4096,
                                                            }
                                                        },
                                                        "stride": 16,
                                                    }
                                                },
                                                "InSlice": {
                                                    "Pair": {
                                                        "left": {
                                                            "Symbol": {
                                                                "symbol": "RowTile",
                                                                "size": 64,
                                                            }
                                                        },
                                                        "right": {
                                                            "Modulo": {
                                                                "inner": {
                                                                    "Symbol": {
                                                                        "symbol": "Hidden",
                                                                        "size": 4096,
                                                                    }
                                                                },
                                                                "modulo": 16,
                                                            }
                                                        },
                                                    }
                                                },
                                            },
                                        },
                                    }
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    vp = tmp_path / "r2_phys.visa.json"
    vp.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(vp)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    c_items = vir.by_origin("contract_op")
    assert len(c_items) == 1 and isinstance(c_items[0], work.Dpe)
    assert c_items[0].inter_slice is True
    sw_items = vir.by_origin("switch_op")
    assert len(sw_items) == 1 and isinstance(sw_items[0], work.Switch)
    ld_items = vir.by_origin("load_32b")
    assert len(ld_items) == 1 and isinstance(ld_items[0], work.Hbm)
    assert ld_items[0].burst == 32

    m = Machine()
    # Pipelined VE: linear_stages=3 does not 3x slow down streaming throughput.
    ve_lin1 = work.Ve(
        "v1",
        524_288,
        0,
        work.ComputeUnit.MAIN,
        dtype=mapping.Scalar.F32,
        slice_ops=8192,
        linear_stages=1,
    )
    ve_lin3 = work.Ve(
        "v3",
        524_288,
        0,
        work.ComputeUnit.MAIN,
        dtype=mapping.Scalar.F32,
        slice_ops=8192,
        linear_stages=3,
    )
    d1 = cost.duration(ve_lin1, MemoryContention.UNCONTENDED, m).midpoint.microseconds
    d3 = cost.duration(ve_lin3, MemoryContention.UNCONTENDED, m).midpoint.microseconds
    assert d3 == d1 and d3 < 3.0


def test_composite_compute_hbm_op_uses_main_not_exclusive_tdma() -> None:
    """A composite op with both DPE/VE and HBM runs on `MAIN` (allowing concurrent `TDMA`)."""
    m = Machine()
    h_in = ly.HbmTensor(name="x", scalar=BF16, chip=ONE, element=mapping.Broadcast(size=1024))
    h_out = h_in.model_copy(update={"name": "y"})
    w_dm = ly.DmTensor(
        name="w",
        scalar=FP8,
        chip=ONE,
        cluster=TWO,
        slice=mapping.Broadcast(size=256),
        element=mapping.Broadcast(size=32768),
    )
    w2_dm = w_dm.model_copy(update={"name": "w2"})
    r_att = sc.Run(
        bind="y",
        op="PagedAttend",
        named="op:att",
        position=(),
        operands=(sc.Operand(name="x"),),
        output="y",
        tu=sc.Tu.MAIN,
    )
    r_ld = sc.Run(
        bind="w",
        op="Transfer",
        named="op:wt",
        position=(),
        operands=(),
        output="w",
        dma=sc.Dma.TENSOR,
    )
    r_ld2 = sc.Run(
        bind="w2",
        op="Transfer",
        named="op:wt2",
        position=(),
        operands=(),
        output="w2",
        dma=sc.Dma.TENSOR,
    )
    sched = sc.ScheduleIr(
        family="u::comp_tdma",
        chips=1,
        counts=(),
        tensors=(h_in, h_out, w_dm, w2_dm),
        body=(r_att, r_ld, r_ld2),
    )
    vir = visa.VisaIr(
        "f",
        1,
        work.Graph(
            (
                work.Hbm("op:att", 262_144, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("op:att", 10**8, BF16, work.ComputeUnit.MAIN),
                work.Hbm("op:wt", 16 << 20, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Hbm("op:wt2", 16 << 20, 256, work.HbmDirection.READ, work.Engine.TDMA),
            ),
            (),
        ),
    )
    prog = pg.build(sched, vir, pg.Envelope(()), m)
    tdma_cap = next(
        lw_i
        for lw_i in prog.laws
        if isinstance(lw_i, pg.law.Capacity) and lw_i.resource is pg.ResourceId.TDMA
    )
    owners = {
        prog.parameters.operations[int(d.owner)].named
        for d in tdma_cap.demands
        if d.owner is not None
    }
    assert {"op:wt", "op:wt2"} <= owners and "op:att" not in owners


def test_coalesced_tileload_realization_derivation_certify_and_unquote_ssa() -> None:
    """Sub-sector `32 B` `TileLoad` coalesces via `256 B` read + `Switch<Sub>` for all consumers."""
    m = Machine()
    h_sym = mapping.Symbol(symbol="Hidden", size=4096)
    r_sym = mapping.Symbol(symbol="RowTile", size=64)
    rc_sym = mapping.Symbol(symbol="RowCap", size=256)
    h_in = ly.HbmTensor(
        name="x_hbm", scalar=BF16, chip=ONE, element=mapping.Pair(left=rc_sym, right=h_sym)
    )
    dm_ld = ly.DmTensor(
        name="ld",
        scalar=BF16,
        chip=ONE,
        cluster=TWO,
        slice=mapping.Stride(inner=h_sym, stride=16),
        element=mapping.Pair(left=r_sym, right=mapping.Modulo(inner=h_sym, modulo=16)),
    )
    dm_n = dm_ld.model_copy(update={"name": "norm_y"})
    dm_a = dm_ld.model_copy(update={"name": "add_y"})
    h_out = h_in.model_copy(update={"name": "st"})
    r_ld = sc.Run(
        bind="ld",
        op="TileLoad",
        named="op:ld",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="x_hbm"),),
        output="ld",
        role=sc.OpRole.LOAD,
        dma=sc.Dma.TENSOR,
    )
    r_norm = sc.Run(
        bind="norm_y",
        op="Normalize",
        named="op:norm",
        position=(),
        operands=(sc.Operand(name="ld"),),
        output="norm_y",
        tu=sc.Tu.MAIN,
    )
    r_add = sc.Run(
        bind="add_y",
        op="Add",
        named="op:add",
        position=(),
        operands=(sc.Operand(name="ld"), sc.Operand(name="norm_y")),
        output="add_y",
        tu=sc.Tu.MAIN,
    )
    r_st = sc.Run(
        bind="st",
        op="TileStore",
        named="op:st",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="x_hbm"), sc.Operand(name="add_y")),
        output="st",
        role=sc.OpRole.STORE,
        dma=sc.Dma.TENSOR,
    )
    loop = sc.Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="x_hbm",
        init="x_hbm",
        bind="out_hbm",
        result="st",
        body=(r_ld, r_norm, r_add, r_st),
    )
    sched = sc.ScheduleIr(
        family="u::coal_ld",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(h_in, dm_ld, dm_n, dm_a, h_out),
        body=(loop,),
    )
    vir = visa.VisaIr(
        "f",
        1,
        work.Graph(
            (
                work.Hbm(
                    "op:ld", 524_288, 32, work.HbmDirection.READ, work.Engine.TDMA, 2, 8, 512, 2
                ),
                work.Ve("op:norm", 524_288, 0, work.ComputeUnit.MAIN, dtype=BF16, slice_ops=1024),
                work.Ve("op:add", 524_288, 0, work.ComputeUnit.MAIN, dtype=BF16, slice_ops=1024),
                work.Hbm(
                    "op:st", 1_048_576, 32, work.HbmDirection.WRITE, work.Engine.TDMA, 2, 8, 512, 2
                ),
            ),
            (),
        ),
    )
    env = pg.Envelope((("Row", range(64, 65)),))
    res = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(res, search.Optimal | search.Bounded)
    assert isinstance(search.certify(res, sched, vir, env, m), Ok)
    tmap = {t.name: t for t in res.schedule.tensors}
    assert isinstance(tmap["ld"], ly.DmTensor)
    assert isinstance(tmap["ld"].slice, mapping.Pair)
    xfers = [
        r
        for st_i in res.schedule.body
        for r in (st_i.body if isinstance(st_i, sc.Each) else (st_i,))
        if isinstance(r, sc.Run) and r.synthesized_dst and r.operands and r.operands[0].name == "ld"
    ]
    assert len(xfers) == 1
    assert (
        isinstance(xfers[0].method, sc.SwitchMethod) and xfers[0].method.tu is work.ComputeUnit.SUB
    )
    assert xfers[0].position == ()
    runs = {
        r.bind: r
        for st_i in res.schedule.body
        for r in (st_i.body if isinstance(st_i, sc.Each) else (st_i,))
        if isinstance(r, sc.Run)
    }
    assert runs["norm_y"].operands[0].name == xfers[0].bind
    assert runs["add_y"].operands[0].name == xfers[0].bind


def test_multistage_inner_row_modulo_shift_and_unquote_ssa() -> None:
    """Inner-loop `ModuloShift` pipelines `TileLoad -> Norm -> Switch -> Tdma` with `()` pos."""
    m = Machine()
    h_sym = mapping.Symbol(symbol="Hidden", size=4096)
    r_sym = mapping.Symbol(symbol="RowTile", size=64)
    rc_sym = mapping.Symbol(symbol="RowCap", size=256)
    h_in = ly.HbmTensor(
        name="x_in", scalar=BF16, chip=ONE, element=mapping.Pair(left=rc_sym, right=h_sym)
    )
    h_acc = h_in.model_copy(update={"name": "y_acc"})
    dm_base = ly.DmTensor(
        name="ld",
        scalar=BF16,
        chip=ONE,
        cluster=TWO,
        slice=mapping.Pair(
            left=mapping.Stride(inner=h_sym, stride=128),
            right=mapping.Modulo(inner=r_sym, modulo=8),
        ),
        element=mapping.Pair(
            left=mapping.Stride(inner=r_sym, stride=8),
            right=mapping.Modulo(inner=h_sym, modulo=128),
        ),
    )
    dm_n = dm_base.model_copy(update={"name": "norm_y"})
    dm_sw = dm_base.model_copy(
        update={
            "name": "sw_y",
            "slice": mapping.Pair(
                left=mapping.Stride(inner=h_sym, stride=128),
                right=mapping.Padding(inner=ONE, padding=8),
            ),
            "element": mapping.Pair(left=r_sym, right=mapping.Modulo(inner=h_sym, modulo=128)),
        }
    )
    dm_bc = dm_sw.model_copy(
        update={
            "name": "bc_y",
            "slice": mapping.Pair(
                left=mapping.Broadcast(size=8),
                right=mapping.Stride(inner=h_sym, stride=128),
            ),
        }
    )
    dm_mm = dm_base.model_copy(update={"name": "mm_y"})
    h_out = h_in.model_copy(update={"name": "st"})
    r_ld = sc.Run(
        bind="ld",
        op="TileLoad",
        named="op:0",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="x_in"),),
        output="ld",
        role=sc.OpRole.LOAD,
        dma=sc.Dma.TENSOR,
    )
    r_norm = sc.Run(
        bind="norm_y",
        op="Normalize",
        named="op:1",
        position=(),
        operands=(sc.Operand(name="ld"),),
        output="norm_y",
        tu=sc.Tu.MAIN,
    )
    r_sw = sc.Run(
        bind="sw_y",
        op="Transfer",
        named="op:2",
        position=(),
        operands=(sc.Operand(name="norm_y"),),
        output="sw_y",
        exec_method=sc.SwitchMethod(
            tu=work.ComputeUnit.MAIN, switch=ly.Broadcast1(slice1=8, slice0=1)
        ),
    )
    r_bc = sc.Run(
        bind="bc_y",
        op="Transfer",
        named="op:3",
        position=(),
        operands=(sc.Operand(name="sw_y"),),
        output="bc_y",
        dma=sc.Dma.TENSOR,
    )
    r_mm = sc.Run(
        bind="mm_y",
        op="Contract",
        named="op:4",
        position=(),
        operands=(sc.Operand(name="bc_y"),),
        output="mm_y",
        tu=sc.Tu.MAIN,
    )
    r_st = sc.Run(
        bind="st",
        op="TileStore",
        named="op:5",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="y_acc"), sc.Operand(name="mm_y")),
        output="st",
        role=sc.OpRole.STORE,
        dma=sc.Dma.TENSOR,
    )
    loop = sc.Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="y_acc",
        init="y_acc",
        bind="out_hbm",
        result="st",
        body=(r_ld, r_norm, r_sw, r_bc, r_mm, r_st),
    )
    sched = sc.ScheduleIr(
        family="u::inner_pipe",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(h_in, h_acc, dm_base, dm_n, dm_sw, dm_bc, dm_mm, h_out),
        body=(loop,),
    )
    vir = visa.VisaIr(
        "f",
        1,
        work.Graph(
            (
                work.Hbm(
                    "op:0", 524_288, 256, work.HbmDirection.READ, work.Engine.TDMA, 2, 8, 512, 2
                ),
                work.Ve("op:1", 524_288, 0, work.ComputeUnit.MAIN, dtype=BF16, slice_ops=1024),
                work.Switch("op:2", 524_288, 1, "Broadcast1", 1, 1024, work.ComputeUnit.MAIN),
                work.Sram("op:3", 4_194_304, 2, False, 64, cross_pe=True),
                work.Dpe("op:4", 3_221_225_472, FP8, work.ComputeUnit.MAIN),
                work.Hbm(
                    "op:5", 524_288, 256, work.HbmDirection.WRITE, work.Engine.TDMA, 2, 8, 512, 2
                ),
            ),
            (),
        ),
    )
    env = pg.Envelope((("Row", range(256, 257)),))
    prog = pg.build(sched, vir, env, m)
    shifted_eligible = {op.named for op in prog.parameters.operations if op.inner_shift}
    assert {"op:0", "op:1", "op:2", "op:3"} <= shifted_eligible
    assert "op:5" not in shifted_eligible

    res = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(res, search.Optimal | search.Bounded)
    assert isinstance(search.certify(res, sched, vir, env, m), Ok)
    inner_loop = next(s for s in res.schedule.body if isinstance(s, sc.Each))
    assert inner_loop.trip_offset == 0
    body_runs = {r.bind: r for r in inner_loop.body if isinstance(r, sc.Run)}
    assert "bc_y_next" in body_runs
    assert body_runs["bc_y_next"].position == ()
    assert "norm_y_next" in body_runs and body_runs["norm_y_next"].position == ()
    assert "sw_y_next" in body_runs and isinstance(body_runs["sw_y_next"].method, sc.SwitchMethod)
    assert body_runs["sw_y_next"].method.tu is work.ComputeUnit.SUB


def test_dedup_regimes_merges_adjacent_identical_regimes_and_certifies() -> None:
    """Adjacent regimes with identical lowered schedules merge into one certified regime."""
    m = Machine()
    r_op = sc.Run(
        bind="y",
        op="Op",
        named="op:0",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="x"),),
        output="y",
        tu=sc.Tu.MAIN,
    )
    loop = sc.Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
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
        family="u::dedup",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(dm_x, dm_y),
        body=(loop,),
    )
    vir = visa.VisaIr(
        "f", 1, work.Graph((work.Dpe("op:0", 10**8, FP8, work.ComputeUnit.MAIN),), ())
    )
    full_env = pg.Envelope((("Row", range(33, 129)),))
    env_a = pg.Envelope((("Row", range(33, 66)),))
    env_b = pg.Envelope((("Row", range(66, 129)),))
    target = pg.resolve_target(m)
    query = part.RegionQuery(full_env, target, BUDGET)
    sa = part.solve_best(sched, vir, query.slice_query(env_a, 0.4))
    sb = part.solve_best(sched, vir, query.slice_query(env_b, 0.4))
    assert isinstance(sa, part.SolvedRegion) and isinstance(sb, part.SolvedRegion)
    rsn = sc.CrossoverReason(low_label="Row<=65", high_label="Row>65")
    ra = part.Regime.from_solved(sa, env_a, rsn, (("Row", 65, rsn),))
    rb = part.Regime.from_solved(sb, env_b)
    merged = part.dedup_regimes((ra, rb), query, lambda q: part.solve_best(sched, vir, q))
    assert isinstance(merged, tuple) and len(merged) == 1
    assert merged[0].envelope == full_env
    assert merged[0].schedule.body == ra.schedule.body


def test_proof_certifies_multi_regime_shifted_coalesced_tileload() -> None:
    """Multi-regime `certify()` matches aliased `dst_tensor` on shifted coalesced `TileLoad`."""
    m = Machine()
    h_sym = mapping.Symbol(symbol="Hidden", size=4096)
    r_sym = mapping.Symbol(symbol="RowTile", size=64)
    rc_sym = mapping.Symbol(symbol="RowCap", size=256)
    h_in = ly.HbmTensor(
        name="x_in", scalar=BF16, chip=ONE, element=mapping.Pair(left=rc_sym, right=h_sym)
    )
    h_acc = h_in.model_copy(update={"name": "y_acc"})
    dm_ld = ly.DmTensor(
        name="ld",
        scalar=BF16,
        chip=ONE,
        cluster=TWO,
        slice=mapping.Stride(inner=h_sym, stride=16),
        element=mapping.Pair(left=r_sym, right=mapping.Modulo(inner=h_sym, modulo=16)),
    )
    dm_n = dm_ld.model_copy(update={"name": "norm_y"})
    h_out = h_in.model_copy(update={"name": "st"})
    r_ld = sc.Run(
        bind="ld",
        op="TileLoad",
        named="op:0",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="x_in"),),
        output="ld",
        role=sc.OpRole.LOAD,
        dma=sc.Dma.TENSOR,
    )
    r_n = sc.Run(
        bind="norm_y",
        op="Normalize",
        named="op:1",
        position=(),
        operands=(sc.Operand(name="ld"),),
        output="norm_y",
        tu=sc.Tu.MAIN,
    )
    r_st = sc.Run(
        bind="st",
        op="TileStore",
        named="op:2",
        position=(sc.Index(var="t"),),
        operands=(sc.Operand(name="y_acc"), sc.Operand(name="norm_y")),
        output="st",
        role=sc.OpRole.STORE,
        dma=sc.Dma.TENSOR,
    )
    loop = sc.Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="y_acc",
        init="y_acc",
        bind="out_hbm",
        result="st",
        body=(r_ld, r_n, r_st),
    )
    sched = sc.ScheduleIr(
        family="u::mr_coal_ld",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(h_in, h_acc, dm_ld, dm_n, h_out),
        body=(loop,),
    )
    vir = visa.VisaIr(
        "f",
        1,
        work.Graph(
            (
                work.Hbm(
                    "op:0", 524_288, 32, work.HbmDirection.READ, work.Engine.TDMA, 2, 8, 512, 2
                ),
                work.Ve("op:1", 524_288, 0, work.ComputeUnit.MAIN, dtype=BF16, slice_ops=1024),
                work.Hbm(
                    "op:2", 1_048_576, 32, work.HbmDirection.WRITE, work.Engine.TDMA, 2, 8, 512, 2
                ),
            ),
            (),
        ),
    )
    env = pg.Envelope((("Row", range(1, 257)),))
    res = search.solve(sched, vir, env, m, BUDGET)
    assert isinstance(res, search.Optimal | search.Bounded)
    assert isinstance(search.certify(res, sched, vir, env, m), Ok)
