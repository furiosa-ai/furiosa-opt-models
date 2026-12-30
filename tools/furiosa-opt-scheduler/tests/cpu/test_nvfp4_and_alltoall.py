from __future__ import annotations

import json

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.plan import (
    Collective,
    Kind,
    Method,
    Op,
    Partition,
    Plan,
    Tensor,
    Undecided,
)
from furiosa_opt_scheduler.ir.work import Engine, Link, LinkKind, MemorySpace
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.choices import Choices
from furiosa_opt_scheduler.search.space.legality import Limits


def test_f4e2m1_block_scale_and_dequant_pricing() -> None:
    """Block-scaled f4e2m1 contractions price microscale HBM loads and Main E2M1 VE decode."""

    def build(weight_dtype: str) -> Graph:
        spec = {
            "chips": 1,
            "axes": {"R": 8, "H": 5376, "I": 5376},
            "tensors": [
                {"id": "x", "axes": ["R", "H"], "dtype": "bf16", "memory": "Hbm"},
                {"id": "w", "axes": ["I", "H"], "dtype": weight_dtype, "memory": "Hbm"},
                {"id": "y", "axes": ["R", "I"], "dtype": "bf16", "memory": "Hbm"},
            ],
            "ops": [
                {
                    "id": "proj",
                    "kind": "Fold",
                    "monoid": {"op": "+", "identity": 0},
                    "product": "mul",
                    "inputs": ["x", "w"],
                    "outputs": ["y"],
                    "reduce_axes": ["H"],
                    "dtype": "bf16",
                }
            ],
        }
        return Graph.model_validate_json(json.dumps(spec))

    fp4_graph, fp8_graph = build("f4e2m1"), build("f8e4m3")
    fp4_cert, fp8_cert = solve(fp4_graph), solve(fp8_graph)
    assert isinstance(fp4_cert, Certificate) and isinstance(fp8_cert, Certificate)
    fp4_cert.verify(fp4_graph)
    fp8_cert.verify(fp8_graph)
    fp4_floor, fp8_floor = fp4_cert.proof.floor, fp8_cert.proof.floor
    assert fp4_floor is not None and fp8_floor is not None
    assert fp4_floor.hbm_us > fp8_floor.hbm_us * 0.55
    assert fp4_floor.vector_us > fp8_floor.vector_us + 10.0
    assert fp4_cert.proof.us > fp8_floor.hbm_us * 0.5 + fp4_floor.vector_us * 0.5


def test_hbm_resident_all_to_all_pdma() -> None:
    """HBM-to-HBM Collective.ALL_TO_ALL prices cleanly over PDMA LinkKind.ALL_TO_ALL."""
    limits = Limits(Machine(chips=4))
    axes = {"Tokens": 1024, "Hidden": 2048}
    space = limits.partition(axes, Partition(chip={"Tokens": 4}))
    assert space is not None
    src = Tensor[Undecided](
        id="dispatch_in", axes=axes, dtype=Scalar.BF16, memory=MemorySpace.HBM, space=space
    )
    dst = Tensor[Undecided](
        id="dispatch_out", axes=axes, dtype=Scalar.BF16, memory=MemorySpace.HBM, space=space
    )
    op = Op[Undecided](
        id="dispatch",
        kind=Kind.TRANSFER,
        inputs=("dispatch_in",),
        outputs=("dispatch_out",),
        dtype=Scalar.BF16,
        reduce_axes=(),
        collective=Collective.ALL_TO_ALL,
        method=None,
        sequence=None,
    )
    places = {src.id: limits.places(src), dst.id: limits.places(dst)}
    cands = list(Choices(limits, op, 0).generate(places))
    pdma_cands = [c for c in cands if c.op.method == Method.PDMA]
    assert pdma_cands
    assert all(
        len(c.items) == 1
        and isinstance(c.items[0], Link)
        and c.items[0].kind == LinkKind.ALL_TO_ALL
        and c.items[0].channel == Engine.PDMA
        for c in pdma_cands
    )
    plan = Plan[Undecided](chips=4, tensors=(src, dst), ops=(op,))
    cert = solve(plan)
    assert isinstance(cert, Certificate)
    cert.verify(plan)
    assert cert.plan.ops[0].method in (Method.PDMA, Method.TDMA)
    assert cert.proof.us > 0.0


def test_f4e2m1_streamed_vs_restored_crossover() -> None:
    """Streamed f4e2m1 beats restored at R<=8, loses at R>8, and solve() tracks both."""

    def build(rows: int) -> Graph:
        spec = {
            "chips": 1,
            "axes": {"R": rows, "H": 1024, "I": 16384},
            "tensors": [
                {"id": "x", "axes": ["R", "H"], "dtype": "bf16", "memory": "Hbm"},
                {"id": "w", "axes": ["I", "H"], "dtype": "f4e2m1", "memory": "Hbm"},
                {"id": "y", "axes": ["R", "I"], "dtype": "bf16", "memory": "Hbm"},
            ],
            "ops": [
                {
                    "id": "proj",
                    "kind": "Fold",
                    "monoid": {"op": "+", "identity": 0},
                    "product": "mul",
                    "inputs": ["x", "w"],
                    "outputs": ["y"],
                    "reduce_axes": ["H"],
                    "dtype": "bf16",
                }
            ],
        }
        return Graph.model_validate_json(json.dumps(spec))

    limits = Limits(Machine(chips=1))
    for rows, want in ((8, Method.STREAM_MAIN), (64, Method.MAIN)):
        graph = build(rows)
        cert = solve(graph)
        assert isinstance(cert, Certificate)
        cert.verify(graph)
        proj = next(o for o in cert.plan.ops if o.id == "proj")
        assert proj.method == want

        local = {t.id: t for t in cert.plan.tensors}
        tile = cert.plan.loops[0].tile
        op = Op[Undecided](
            id="proj",
            kind=Kind.CONTRACT,
            inputs=proj.inputs,
            outputs=proj.outputs,
            dtype=proj.dtype,
            reduce_axes=proj.reduce_axes,
            method=None,
            sequence=None,
        )
        places = {
            n: limits.places(
                Tensor[Undecided](
                    id=n,
                    axes={
                        a: (ext if (ext := tile.get(a)) is not None else sz)
                        for a, sz in local[n].axes.items()
                    },
                    dtype=local[n].dtype,
                    memory=local[n].memory,
                    space=local[n].space,
                )
            )
            for n in (*proj.inputs, *proj.outputs)
        }
        cands = list(Choices(limits, op, 0).generate(places))
        by_method: dict[Method, float] = {}
        for c in cands:
            assert c.op.method is not None
            us = sum(
                duration(it, MemoryContention.UNCONTENDED, limits.machine).midpoint.microseconds
                for it in c.items
            )
            if c.op.method not in by_method or us < by_method[c.op.method]:
                by_method[c.op.method] = us
        assert Method.STREAM_MAIN in by_method and Method.MAIN in by_method
        if rows <= 8:
            assert by_method[Method.STREAM_MAIN] < by_method[Method.MAIN]
        else:
            assert by_method[Method.MAIN] < by_method[Method.STREAM_MAIN]
