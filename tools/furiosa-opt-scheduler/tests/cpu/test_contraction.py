from collections.abc import Sequence
from math import isclose

import pytest

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.plan import Kind, Op, Partition, Tensor, Undecided
from furiosa_opt_scheduler.ir.work import ComputeUnit, Dpe, MemorySpace
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.machine.chip import Drain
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
