from __future__ import annotations

import os
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pytest
from test_fluid_contention import make_graph

from furiosa_opt_scheduler.cli.direct import DirectOpts
from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.cost.visa_fold import MAX_REPLAY_EVENTS, price_resolved_stmts
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.visa.program import resolve_program
from furiosa_opt_scheduler.ir.work import ComputeUnit, Dpe, Link, LinkKind, Switch
from furiosa_opt_scheduler.machine import Duration, Interval, Machine, MemoryContention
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


@dataclass(frozen=True)
class Capture:
    name: str
    digest: str
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class Receipt:
    capture: Capture
    launch: DirectOpts
    measured: int
    arm: str = ""
    floor: int = 0


JOINT = Capture(
    "w5h3/cap",
    "49c513e017384997f84f68865481f116dec9bff389883b0800f592c8262e3195",
    ("ag_pdma", "a2a_pdma", "ve_sub", "dm_fuse"),
)
PROD = Capture(
    "h3v2_r5_h3_v2_prod", "2c9ad3a0041b03f0ebf8c6a25ebdc57a3aabc2a59fd39807b35164dc98ba410a"
)
TDMA = Capture(
    "h3v2_r5_h3_v2_tdma", "8957a3391c4c964299ab60234313b57138cce09b5ad4add89299d02719608264"
)
NEMO = Capture(
    "w5/nemo_v2_capture",
    "ec2ad2f933801b0137dc3922c8484feb7bcce98a3493f0db81522fdc4af5a0f8",
    ("sub_activation",),
)
QWEN = Capture(
    "qwen3_8b_v2_capture",
    "799a585978627cf85e92945b59865195bb08c2a319db9cab091fc6ea6fd721f3",
    ("prefetch_weights", "split_down_input", "quantize_on_sub"),
)
OLD = DirectOpts(param=("24=9472", "25=37888"))
NEW = DirectOpts(param=("17=9472", "18=37888"))


def launch(rows: int, shape: int, wide: tuple[int, ...]) -> DirectOpts:
    params = (rows, int(bool(shape)), 0 if shape else rows, 0, 0, 0, *wide, 0)
    ids = (18, 51, 25, 26, 27, 28, 35, 36, 37, 38)
    counts = tuple(f"{k}={v}" for k, v in zip(ids, params, strict=True))
    return DirectOpts(
        param=counts + (() if shape else ("40=64" if rows == 1 else "40=1024",)),
        scalar=tuple(f"{k}={shape}" for k in (43, 183, 328))
        + tuple(f"{k}={320 if shape else 0}" for k in (75, 115, 215, 255, 360, 400)),
    )


RECEIPTS = {
    "8feb9ff4d8-pdma": Receipt(PROD, OLD, 88619),
    "8feb9ff4d8-tdma": Receipt(TDMA, OLD, 100899),
    "64754766e6-1101": Receipt(JOINT, NEW, 80973, "1101"),
    "64754766e6-1100": Receipt(JOINT, NEW, 81089, "1100"),
    "64754766e6-1111": Receipt(JOINT, NEW, 81941, "1111"),
    "nemo-1024": Receipt(NEMO, DirectOpts(param=("16=1024", "24=0")), 45947, "0", 39500),
    "nemo-2048": Receipt(NEMO, DirectOpts(param=("16=2048", "24=0")), 84134, "0", 78000),
    "nemo-2k": Receipt(NEMO, DirectOpts(param=("16=2048", "24=2048")), 95452, "0", 85800),
    "nemo-4k": Receipt(NEMO, DirectOpts(param=("16=2048", "24=4096")), 102123, "0", 92500),
    "qwen-d1": Receipt(QWEN, launch(1, 0, (1, 4, 1)), 8498, "100"),
    "qwen-d32": Receipt(QWEN, launch(32, 0, (8, 2, 8)), 24084, "100"),
    "qwen-p128": Receipt(QWEN, launch(128, 6, (0, 0, 0)), 10862, "100"),
    "qwen-p1024": Receipt(QWEN, launch(1024, 1, (0, 0, 0)), 50379, "100"),
}


@pytest.mark.parametrize("name", RECEIPTS)
def test_silicon_bracket(name: str) -> None:
    root = os.environ.get("VISA_RECEIPTS")
    if not root:
        pytest.skip("set VISA_RECEIPTS to the recorded VISA capture directory")
    case = RECEIPTS[name]
    path = Path(root) / f"{case.capture.name}.visa.json"
    assert sha256(path.read_bytes()).hexdigest() == case.capture.digest
    loaded = case.launch.load(path)
    assert isinstance(loaded, Ok), loaded
    prog, _ = loaded.value
    picks = dict(zip(case.capture.choices, (bit == "1" for bit in case.arm), strict=True))
    resolved = resolve_program(prog, picks)
    assert isinstance(resolved, Ok), resolved
    costs: list[Interval] = []
    for limit in (0, MAX_REPLAY_EVENTS) if picks else (MAX_REPLAY_EVENTS,):
        price = price_resolved_stmts(
            resolved.value, Machine(chips=prog.chips), dict(prog.scalars), replay_limit=limit
        )
        assert isinstance(price, Ok), price
        assert price.value.total.midpoint.microseconds >= case.floor
        costs.append(price.value.total)
    measured = Duration(case.measured)
    if all(measured in cost for cost in costs):
        return
    folded, full = costs[0], costs[-1]
    detail = f"{name}: {case.measured} us vs {folded}, full replay {full}"
    if name in ("qwen-d32", "qwen-p1024") and measured in full and measured < folded.lower:
        pytest.xfail(f"Folded engine windows lose cross-trip overlap: {detail}")
    if name == "qwen-p128" and measured < full.lower <= folded.lower:
        pytest.xfail(f"Single TDMA lock cannot overlap queued transfers on disjoint PEs: {detail}")
    if name in ("nemo-2048", "nemo-2k", "nemo-4k") and measured > max(c.upper for c in costs):
        pytest.xfail(f"Ready-event replay omits compiler issue and publication waits: {detail}")
    assert all(measured in cost for cost in costs), detail
