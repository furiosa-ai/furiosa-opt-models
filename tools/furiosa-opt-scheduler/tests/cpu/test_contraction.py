import json
from collections.abc import Sequence
from math import isclose

import pytest

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.plan import (
    Kind,
    Method,
    Op,
    Partition,
    Plan,
    PlanError,
    Tensor,
    Undecided,
)
from furiosa_opt_scheduler.ir.work import ComputeUnit, Dpe, MemorySpace, Switch
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.machine.chip import Drain
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.choices import Choices
from furiosa_opt_scheduler.search.space.legality import Limits


@pytest.mark.parametrize(
    "dtype,rows,cycles",
    [
        (Scalar.F8E4M3, 4, 4000),
        (Scalar.F8E4M3, 8, 2000),
        (Scalar.F8E4M3, 16, 1000),
        (Scalar.F8E4M3, 24, 4000 / 3),
        (Scalar.BF16, 4, 4000),
        (Scalar.BF16, 8, 2000),
    ],
)
def test_array_utilization(dtype: Scalar, rows: int, cycles: float) -> None:
    """A partial row group pays for a whole issue, excluding fixed launch time."""
    machine = Machine()
    chip = machine.chip
    item = Dpe("dot", chip.slices * 512_000, dtype, ComputeUnit.MAIN).mapped(chip, rows)
    cost = duration(item, MemoryContention.UNCONTENDED, machine)
    dpe = chip.cluster.pe.tu.dpe
    body = cost.lower.microseconds - dpe.tail(item.drain) * 1e6 / chip.core_clock + 0.05
    assert isclose(body, cycles / 1000)
    assert item.rows == rows


def test_array_drain() -> None:
    dpe = Machine().chip.cluster.pe.tu.dpe
    assert dpe.tail(Drain(32, 2, 17)) == 1580
    assert dpe.tail(Drain(32, 8, 8, transposed=True)) == 1664
    assert dpe.tail(Drain(64, 4, 32, transposed=True, scaled=True)) == 2352


@pytest.mark.parametrize(
    "memory,inputs,parts",
    [
        (MemorySpace.TRF, ("x", "w"), 1),
        (MemorySpace.TRF, ("w", "x"), 1),
        (MemorySpace.DM, ("x", "w"), 1),
        (MemorySpace.DM, ("x", "w"), 4),
    ],
)
def test_stationary_rows(memory: MemorySpace, inputs: Sequence[str], parts: int) -> None:
    """Only local free axes of the stationary input reuse a fetched operand."""
    limits = Limits(Machine())
    dtype = Scalar.F8E4M3
    places = {
        name: limits.places(
            Tensor[Undecided](
                id=name, axes=axes, dtype=dtype, memory=space, space=None, partitions=(part,)
            )
        )
        for name, axes, space, part in [
            ("x", {"m": 1024, "k": 4096}, memory, Partition(slice={"m": 64}, lane={"m": 8})),
            ("w", {"k": 4096, "n": 64}, MemorySpace.DM, Partition(slice={"_": 64})),
            ("y", {"m": 1024, "n": 64}, MemorySpace.DM, Partition(slice={"m": 64})),
        ]
    }
    op = Op[Undecided](
        id="dot",
        kind=Kind.CONTRACT,
        inputs=tuple(inputs),
        outputs=("y",),
        dtype=dtype,
        reduce_axes=("k",),
        strip={"m": 1024 // parts} if parts > 1 else {},
        method=None,
        sequence=None,
    )
    candidates = list(Choices(limits, op, 0).generate(places))
    assert candidates
    for candidate in candidates:
        dots = [i for i in candidate.items if isinstance(i, Dpe)]
        assert [i.rows for i in dots] == [16 // parts] * parts
        assert {i.unit for i in dots} == {ComputeUnit.MAIN}


def test_unrestricted_graph_no_unbuffered_switch() -> None:
    """An unrestricted contraction never emits a standalone unbuffered Switch."""
    data = {
        "chips": 1,
        "axes": {"M": 64, "H": 256, "F": 2048},
        "tensors": [
            {"id": "x0", "axes": ["M", "H"], "dtype": "bf16"},
            {"id": "x", "axes": ["M", "H"], "dtype": "bf16"},
            {"id": "r", "axes": ["M"], "dtype": "bf16"},
            {"id": "w", "axes": ["H", "F"], "dtype": "bf16"},
            {"id": "y", "axes": ["M", "F"], "dtype": "bf16"},
        ],
        "ops": [
            {"id": "prep", "kind": "Map", "inputs": ["x0"], "outputs": ["x"], "dtype": "bf16"},
            {
                "id": "rms",
                "kind": "Fold",
                "inputs": ["x"],
                "outputs": ["r"],
                "dtype": "bf16",
                "reduce_axes": ["H"],
                "monoid": {"op": "+", "identity": 0},
            },
            {
                "id": "dot",
                "kind": "Fold",
                "product": "mul",
                "inputs": ["x", "w"],
                "outputs": ["y"],
                "dtype": "bf16",
                "reduce_axes": ["H"],
                "monoid": {"op": "+", "identity": 0},
            },
        ],
    }
    graph = Graph.model_validate_json(json.dumps(data))
    cert = solve(graph)
    assert isinstance(cert, Certificate)
    Certificate.model_validate_json(cert.model_dump_json()).verify(graph)
    dot = next(op for op in cert.plan.ops if op.id == "dot")
    assert Method.SWITCH_SUB not in dot.routes.values()
    if Method.SWITCH_MAIN in dot.routes.values():
        assert dot.method == Method.SWITCH_MAIN


@pytest.mark.parametrize(
    "x_part,ports,routes,legal",
    [
        (
            Partition(slice={"_": 64}),
            {"w": Partition(slice={"_": 64})},
            {"w": Method.SWITCH_SUB},
            False,
        ),
        (
            Partition(slice={"M": 4, "_": 16}),
            {"x": Partition(slice={"_": 64}), "w": Partition(slice={"_": 64})},
            {},
            False,
        ),
        (
            Partition(slice={"_": 64}),
            {"w": Partition(slice={"_": 64})},
            {"w": Method.SWITCH_MAIN},
            True,
        ),
    ],
)
def test_contraction_switch_legality(
    x_part: Partition, ports: dict[str, Partition], routes: dict[str, Method], legal: bool
) -> None:
    """Wrong-unit and dual switches are rejected; a valid MAIN switch on the fetched input works."""
    limits = Limits(Machine(chips=1))
    shapes = {"x": {"M": 64, "H": 256}, "w": {"H": 256, "F": 64}, "y": {"M": 64, "F": 64}}
    layouts = {
        "x": x_part,
        "w": Partition(slice={"F": 4, "_": 16}),
        "y": Partition(slice={"_": 64}),
    }
    tensors = tuple(
        Tensor[Undecided](
            id=name,
            axes=shapes[name],
            dtype=Scalar.BF16,
            memory=MemorySpace.DM,
            space=limits.partition(shapes[name], layouts[name]),
        )
        for name in ("x", "w", "y")
    )
    resolved_ports = {name: limits.partition(shapes[name], part) for name, part in ports.items()}
    assert all(p is not None for p in resolved_ports.values())
    op = Op[Undecided](
        id="dot",
        kind=Kind.CONTRACT,
        inputs=("x", "w"),
        outputs=("y",),
        dtype=Scalar.BF16,
        reduce_axes=("H",),
        method=None,
        sequence=None,
        ports={k: v for k, v in resolved_ports.items() if v is not None},
        routes=routes,
    )
    plan = Plan[Undecided](chips=1, tensors=tensors, ops=(op,))
    if not legal:
        with pytest.raises(PlanError):
            solve(plan)
        return
    cert = solve(plan)
    assert isinstance(cert, Certificate)
    Certificate.model_validate_json(cert.model_dump_json()).verify(plan)
    dot = cert.plan.ops[0]
    assert dot.method == Method.SWITCH_MAIN
    places = {t.id: limits.places(t) for t in tensors}
    cands = list(Choices(limits, op, 0).generate(places))
    assert cands
    assert all(not any(isinstance(i, Switch) for i in c.items) for c in cands)
    assert all(
        any(
            isinstance(i, Dpe) and i.fetch is not None and i.fetch.unit == ComputeUnit.MAIN
            for i in c.items
        )
        for c in cands
    )


@pytest.mark.parametrize(
    "axes,x_mem,x_part,w_mem,w_part,y_part,expected_macs",
    [
        (
            {"M": 256, "H": 512, "F": 256},
            MemorySpace.DM,
            Partition(slice={"M": 4, "_": 64}),
            MemorySpace.TRF,
            Partition(slice={"_": 4, "H": 64}),
            Partition(slice={"M": 4, "F": 64}),
            134_217_728,
        ),
        (
            {"M": 64, "H": 512, "F": 64},
            MemorySpace.HBM,
            None,
            MemorySpace.DM,
            Partition(slice={"H": 64}),
            Partition(slice={"M": 64}),
            8_388_608,
        ),
    ],
)
def test_contraction_depth_order_independent(
    axes: dict[str, int],
    x_mem: MemorySpace,
    x_part: Partition | None,
    w_mem: MemorySpace,
    w_part: Partition,
    y_part: Partition,
    expected_macs: int,
) -> None:
    """Per-slice reduction depth uses joint sharding and is invariant to operand order."""
    limits = Limits(Machine(chips=1))
    shapes = {
        "x": {"M": axes["M"], "H": axes["H"]},
        "w": {"H": axes["H"], "F": axes["F"]},
        "y": {"M": axes["M"], "F": axes["F"]},
    }
    x_space = limits.partition(shapes["x"], x_part) if x_part is not None else None
    w_space = limits.partition(shapes["w"], w_part)
    y_space = limits.partition(shapes["y"], y_part)
    assert w_space is not None and y_space is not None
    tensors = (
        Tensor[Undecided](id="x", axes=shapes["x"], dtype=Scalar.BF16, memory=x_mem, space=x_space),
        Tensor[Undecided](id="w", axes=shapes["w"], dtype=Scalar.BF16, memory=w_mem, space=w_space),
        Tensor[Undecided](
            id="y", axes=shapes["y"], dtype=Scalar.BF16, memory=MemorySpace.DM, space=y_space
        ),
    )
    places = {t.id: limits.places(t) for t in tensors}
    latencies: list[float] = []
    for order in (("x", "w"), ("w", "x")):
        op = Op[Undecided](
            id="dot",
            kind=Kind.CONTRACT,
            inputs=order,
            outputs=("y",),
            dtype=Scalar.BF16,
            reduce_axes=("H",),
            method=None,
            sequence=None,
        )
        cands = list(Choices(limits, op, 0).generate(places))
        assert cands
        for cand in cands:
            dots = [i for i in cand.items if isinstance(i, Dpe)]
            assert dots
            assert sum(d.macs for d in dots) == expected_macs
        plan = Plan[Undecided](chips=1, tensors=tensors, ops=(op,))
        cert = solve(plan)
        assert isinstance(cert, Certificate)
        Certificate.model_validate_json(cert.model_dump_json()).verify(plan)
        latencies.append(cert.proof.us)
    if w_mem == MemorySpace.TRF:
        assert isclose(latencies[0], latencies[1], rel_tol=1e-9, abs_tol=1e-9)
