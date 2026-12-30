import json

import pytest

from furiosa_opt_scheduler.cost.duration import Pricing
from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.plan import Partition, Plan, Undecided
from furiosa_opt_scheduler.ir.visa.program import Parser, ProgCmd
from furiosa_opt_scheduler.ir.visa.schema import RawTensorOp, VisaOpKind
from furiosa_opt_scheduler.ir.visa.tu import Registers, lower_tu
from furiosa_opt_scheduler.ir.work import Allocation, ComputeUnit, MemorySpace, Ve
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.space.packets import runs
from furiosa_opt_scheduler.search.space.tiles import Table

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


@pytest.mark.parametrize("run,period", [(1, 20), (2, 26), (3, 32), (4, 36), (7, 60), (8, 68)])
def test_swap_period(run: int, period: int) -> None:
    item = Ve(
        "zip",
        run * 80,
        1,
        MAIN,
        slice_ops=run * 80,
        run=run,
    )
    assert PRICE.price(item).lower.microseconds == pytest.approx(0.16 + 10 * period / 2000)


@pytest.mark.parametrize(
    "run,starts,scratch,cycles",
    [
        (3, [0], 16, 42),
        (3, [0, 32], 16, 60),
        (8, [0, 64], 16, 160),
        (8, [0], 32, 232),
        (1, [0], 32, 30),
        (16, [], 0, 132),
    ],
)
def test_register_conflicts(run: int, starts: list[int], scratch: int, cycles: int) -> None:
    """Register tags alias by set, not by total footprint."""
    registers = tuple(range(i, i + run) for i in starts)
    item = Ve(
        "zip",
        run * 8,
        len(starts),
        MAIN,
        run=run,
        packets=run,
        registers=registers,
        scratch=scratch,
    )
    assert PRICE.ve(item).lower.microseconds == pytest.approx(0.16 + cycles / 2000)


def test_vector_clock() -> None:
    item = Ve("exp", 8192, 1, SUB, dtype=Scalar.F32, slice_ops=8192, sfu_ops=1)
    chip = PRICE.machine.chip
    service = 8192 / chip.cluster.pe.tu.ve.sfu_ops_per_cycle / (1 - chip.clock_tolerance)
    assert PRICE.ve(item).upper.microseconds == pytest.approx(0.22 + service / 1000)


def test_run_domain() -> None:
    assert set(runs(168)) == {1, 2, 3, 4, 7, 8}
    assert set(runs(9)) == {1, 3}


@pytest.mark.parametrize("inputs", ["xws", "xwss"])
def test_graph_registers(inputs: str) -> None:
    axes = dict(M=512, K=128)
    part = Partition(cluster={"M": 2}, slice={"M": 256})
    space = Limits(Machine(chips=1)).partition(axes, part)
    assert space
    tensors = [
        dict(
            id=n,
            axes=list(axes),
            memory="Vrf" if n == "s" else "Dm",
            dtype="bf16",
            space=space.model_dump(mode="json"),
        )
        for n in "xwsy"
    ]
    op = dict(id="zip", kind="ZipWith", inputs=list(inputs), outputs=["y"], dtype="bf16")
    data = dict(chips=1, axes=axes, tensors=tensors, ops=[op])
    graph = Graph.model_validate_json(json.dumps(data))
    result = solve(graph)
    assert isinstance(result, Certificate)
    Certificate.model_validate_json(result.model_dump_json()).verify(graph)
    fixed = Plan[Undecided].model_validate_json(result.plan.model_dump_json())
    (item,) = Table.of(fixed).groups[0][0].rows[0].items
    assert isinstance(item, Ve) and item.registers == (range(8),)
    assert item.scratch == 8 and item.vrf_slots == inputs.count("s")
    assert result.proof.vrf_per_slice == 256
    assert result.proof.fast_us == pytest.approx(0.250)


@pytest.mark.parametrize("reads", [[3], [3, 3], [3, 4], [3, 5]])
def test_register_aliases(reads: list[int]) -> None:
    operand = {"Symbol": {"symbol": "Operand", "size": 2}}
    order = {"Pair": {"left": operand, "right": {"Broadcast": {"size": 8}}}}
    shape = {"region": "Sram", "mappings": {"InSlice": {"Symbol": {"symbol": "N", "size": 128}}}}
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
                inputs=dict(sram_input=1, interleaved_input=2, vrf_inputs=reads),
            )
        )
    )
    parser = Parser("zip", 1, {}, roots={4: (3,)})
    parser.registers.record(3, Allocation("scale", MemorySpace.VRF, 256, 256, slice_allocated=256))
    result = parser.tensor_op(ProgCmd(0, "zip", (), ()), {VisaOpKind.TU: op})
    if 5 in reads:
        assert isinstance(result, Err)
        return
    assert isinstance(result, Ok)
    (cmd,) = result.value
    assert isinstance(cmd, ProgCmd)
    (item,) = cmd.items
    assert isinstance(item, Ve) and item.vrf_slots == len(reads)
    assert item.run == 8 and item.registers == (range(8),) and item.scratch == 8
    assert PRICE.price(item).lower.microseconds == pytest.approx(0.250)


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
    assert (item.run, item.packets, item.registers, item.fetch_bytes) == (7, 7, (range(21),), 224)
    assert PRICE.price(item).lower.microseconds == pytest.approx(0.16 + 98 / 2000)


def test_interleaved_work() -> None:
    operand = {"Symbol": {"symbol": "Operand", "size": 2}}
    order = {"Pair": {"left": operand, "right": {"Broadcast": {"size": 8}}}}
    shape = {"region": "Sram", "mappings": {"InSlice": {"Symbol": {"symbol": "N", "size": 64}}}}
    fetch = dict(
        fs_output_shape={"mappings": {"InSlice": order}},
        sram_input_shape=shape,
        sram_input_element_type="Bfloat16",
        interleave_label="Operand",
    )
    axes = [{"Axis": {"axis": {"size": n}}} for n in (2, 64)]
    vau = dict(
        split_layer="Buffering",
        input_shape=dict(shape=[["InSlice", axes]]),
        float_cluster=[dict(op="MulF"), dict(op="AddF")],
    )
    op = RawTensorOp.model_validate_json(
        json.dumps(dict(args=dict(fetch_args=fetch, ve_args=dict(vau=vau))))
    )
    (item,) = lower_tu(op, "zip")
    assert isinstance(item, Ve)
    assert (item.slice_ops, item.linear_stages, item.fetch_bytes) == (64, 2, 256)


def test_main_fetch_and_receiver_law() -> None:
    """Main fetches at 32 B/ns (`main_fetch=16`) while same-slice reduces take 2 TCP cycles/pkt."""
    chip = PRICE.machine.chip
    assert chip.cluster.pe.sram.main_fetch == 16
    fetch_bound = Ve(
        "read",
        40960,
        1,
        MAIN,
        inter_slice=True,
        dtype=Scalar.F32,
        slice_ops=40960,
        fetch_bytes=327680,
        interleaved_owner=True,
    )
    assert PRICE.price(fetch_bound).lower.microseconds == pytest.approx(327680 / (16 * 2000))
    same_owner = Ve(
        "reduce",
        40960,
        1,
        MAIN,
        inter_slice=True,
        dtype=Scalar.F32,
        slice_ops=40960,
        fetch_bytes=163840,
        interleaved_owner=False,
    )
    assert PRICE.price(same_owner).lower.microseconds == pytest.approx(0.28 + 5120 * 4 / 2000)


@pytest.mark.parametrize("run", [1, 8, None])
def test_register_cache_overflow(run: int | None) -> None:
    """Register operands exceeding the 32-line cache price the 11.5 cy/line overflow floor."""
    registers = (range(0, 64), range(64, 128))
    item = Ve(
        "rotate",
        512,
        2,
        MAIN,
        slice_ops=512,
        packets=64,
        run=run,
        registers=registers,
    )
    assert PRICE.ve(item).lower.microseconds == pytest.approx(0.16 + round(128 * 11.5) / 2000)


def test_vrf_bank_modulo_conflict() -> None:
    """Two VRF operands colliding mod 8 pay 4.09 cy/pkt; 9-row stagger removes the bank stall."""

    def make(regs: tuple[range, ...]) -> float:
        it = Ve("u", 8192, 2, SUB, dtype=Scalar.F32, slice_ops=8192, packets=2048, registers=regs)
        return PRICE.ve(it).lower.microseconds

    t_bad = make((range(0, 8), range(8, 16)))
    t_stagger = make((range(0, 8), range(9, 17)))
    assert t_bad == pytest.approx(0.16 + 2048 * 4.09 / 1000)
    assert t_stagger == pytest.approx(0.16 + 2048 / 1000)
    assert make((range(0, 9), range(9, 18))) == pytest.approx(t_stagger)
    assert t_bad / t_stagger > 3.0
