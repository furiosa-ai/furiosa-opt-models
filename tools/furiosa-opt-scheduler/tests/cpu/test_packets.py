import json

import pytest

from furiosa_opt_scheduler.cost.duration import Pricing
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.visa.schema import RawTensorOp
from furiosa_opt_scheduler.ir.visa.tu import Registers, lower_tu
from furiosa_opt_scheduler.ir.work import Allocation, ComputeUnit, MemorySpace, Ve
from furiosa_opt_scheduler.machine import Machine, MemoryContention

PRICE = Pricing(Machine(), MemoryContention.UNCONTENDED)
MAIN, SUB = ComputeUnit.MAIN, ComputeUnit.SUB


@pytest.mark.parametrize("dtype", [Scalar.BF16, Scalar.F32])
def test_single_operand(dtype: Scalar) -> None:
    item = Ve("map", 8192, 1, MAIN, dtype=dtype, slice_ops=8192, fetch_bytes=dtype.byte_size(8192))
    assert PRICE.price(item).lower.microseconds == pytest.approx(0.16 + 1024 * 4 / 2000)


@pytest.mark.parametrize(
    "unit,alternate,cycles", [(MAIN, False, 4), (MAIN, True, 2), (SUB, True, 8), (SUB, False, 8)]
)
def test_owner_order(unit: ComputeUnit, alternate: bool, cycles: int) -> None:
    item = Ve(
        "max",
        40960,
        1,
        unit,
        True,
        Scalar.F32,
        slice_ops=40960,
        fetch_bytes=163840,
        interleaved_owner=alternate,
    )
    assert PRICE.price(item).lower.microseconds == pytest.approx(0.28 + 5120 * cycles / 2000)


@pytest.mark.parametrize("run,period", [(1, 20), (2, 26), (4, 36), (7, 60), (8, 68), (16, 132)])
def test_swap_period(run: int, period: int) -> None:
    item = Ve(
        "zip",
        run * 80,
        1,
        MAIN,
        slice_ops=run * 80,
        run=run,
        scale_lines=32 - run,
    )
    assert PRICE.price(item).lower.microseconds == pytest.approx(0.16 + 10 * period / 2000)


def test_cache_limit() -> None:
    ve = PRICE.machine.chip.cluster.pe.tu.ve
    assert ve.period(7, 21) == 60
    assert ve.period(21, 21) is None
    assert ve.period(3, 0) is None


def test_vector_clock() -> None:
    item = Ve("exp", 8192, 1, SUB, dtype=Scalar.F32, slice_ops=8192, sfu_ops=1)
    chip = PRICE.machine.chip
    service = 8192 / chip.cluster.pe.tu.ve.sfu_ops_per_cycle / (1 - chip.clock_tolerance)
    assert PRICE.ve(item).upper.microseconds == pytest.approx(0.22 + service / 1000)


def test_interleaved_fetch() -> None:
    run = {"Symbol": {"symbol": "X", "size": 7}}
    operand = {"Symbol": {"symbol": "Operand", "size": 2}}
    order = {"Pair": {"left": operand, "right": run}}
    shape = {"region": "Sram", "mappings": {"InSlice": {"Symbol": {"symbol": "N", "size": 56}}}}
    fetch = dict(
        fs_output_shape={"mappings": {"InSlice": order}},
        sram_input_shape=shape,
        sram_input_element_type="Bfloat16",
        interleave_label="Operand",
    )
    op = RawTensorOp.model_validate_json(
        json.dumps(
            dict(
                args=dict(fetch_args=fetch, ve_args=dict(vau=dict(split_layer="Buffering"))),
                inputs=dict(sram_input=1, interleaved_input=2, vrf_inputs=[3]),
            )
        )
    )
    registers = Registers()
    registers.record(3, Allocation("scale", MemorySpace.VRF, 672, 672, slice_allocated=672))
    (item,) = registers.bind(lower_tu(op, "zip"), op.read_vars())
    assert isinstance(item, Ve)
    assert (item.run, item.packets, item.scale_lines, item.fetch_bytes) == (7, 7, 21, 224)
    assert PRICE.price(item).lower.microseconds == pytest.approx(0.16 + 60 / 2000)
