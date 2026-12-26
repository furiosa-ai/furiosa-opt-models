from __future__ import annotations

import pytest
from test_fluid_contention import make_graph

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.work import ComputeUnit, Dpe, Link, LinkKind, Switch
from furiosa_opt_scheduler.machine import Duration, Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok

MAIN = ComputeUnit.MAIN
CHIPS = Machine(chips=4)
SCORE = Switch("score", 2_097_152, 32, "Broadcast01", 1, 4096, MAIN, slice1=32)


@pytest.mark.parametrize(
    ("item", "measured"),
    [
        (Dpe("qkv", 1_409_286_144, Scalar.BF16, MAIN, inter_slice=True), 11.60),
        (Dpe("output", 4_932_501_504, Scalar.BF16, MAIN, inter_slice=True), 38.48),
        (Dpe("score", 2_684_354_560, Scalar.BF16, MAIN, fetch=SCORE), 21.04),
        (
            Dpe("value", 2_852_126_720, Scalar.BF16, MAIN, inter_slice=True, output=Scalar.F32),
            22.56,
        ),
        (Link("window", 8_257_536, 4, LinkKind.ALL_GATHER), 199.77),
    ],
    ids=["qkv", "output", "score", "value", "pcie"],
)
def test_solo_bracket(item: Dpe | Link, measured: float) -> None:
    if isinstance(item, Dpe):
        item = item.mapped(CHIPS.chip, 8)
    solo = duration(item, MemoryContention.UNCONTENDED, CHIPS)
    assert Duration(measured) in solo
    replay = simulate_fluid(make_graph((item,)), CHIPS)
    assert isinstance(replay, Ok)
    assert Duration(measured) in replay.value[1]


@pytest.mark.parametrize(
    "macs,measured", [(4_026_531_840, 16.549), (2_684_354_560, 11.424), (9_395_240_960, 37.024)]
)
def test_reduced_projection(macs: int, measured: float) -> None:
    item = Dpe("projection", macs, Scalar.F8E4M3, MAIN, inter_slice=True, output=Scalar.BF16)
    assert Duration(measured) in duration(
        item.mapped(CHIPS.chip, 8), MemoryContention.UNCONTENDED, CHIPS
    )
