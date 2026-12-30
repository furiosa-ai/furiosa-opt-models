import pytest

from furiosa_opt_scheduler.cost.transfer_synth import Boundary
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.plan import (
    Kind,
    Layout,
    Method,
    Op,
    Partition,
    PlanError,
    Tensor,
    Undecided,
)
from furiosa_opt_scheduler.ir.work import MemorySpace
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.space.choices import Choices
from furiosa_opt_scheduler.search.space.legality import Limits, Placement
from furiosa_opt_scheduler.search.space.period import cycle_of
from furiosa_opt_scheduler.search.space.pipeline import Pipeline


@pytest.mark.parametrize(
    ("memory", "limit"),
    [(MemorySpace.TRF, 65536), (MemorySpace.VRF, 8192), (MemorySpace.DM, 458752)],
)
def test_storage_boundary(memory: MemorySpace, limit: int) -> None:
    limits = Limits(Machine())

    def make(size: int) -> Tensor[Undecided]:
        one = mp.Broadcast(size=1)
        return Tensor[Undecided](
            id="x",
            axes={"k": size // 2},
            dtype=mp.Scalar.BF16,
            memory=memory,
            space=Layout(
                chip=one,
                cluster=one,
                slice=one,
                lane=one,
                element=mp.Symbol(symbol="k", size=size // 2),
            ),
        )

    assert limits.places(make(limit))[0].per_slice == limit
    with pytest.raises(PlanError):
        limits.places(make(limit + 8))


@pytest.mark.parametrize("size", [32768, 32776, 65536])
def test_trf_slots(size: int) -> None:
    """Only concurrent copies of a register operand divide the slice capacity."""
    limits = Limits(Machine())
    x = Tensor[Undecided](
        id="x",
        axes={"k": size},
        dtype=mp.Scalar.F8E4M3,
        memory=MemorySpace.DM,
        space=None,
        partitions=(Partition(),),
    )
    reg = x.model_copy(update={"id": "r", "memory": MemorySpace.TRF})
    fill = Op[Undecided](
        id="fill",
        kind=Kind.TRANSFER,
        inputs=("x",),
        outputs=("r",),
        dtype=x.dtype,
        reduce_axes=(),
        method=Method.SUB,
        sequence=None,
    )
    places = {t.id: limits.places(t) for t in (x, reg)}
    candidates = Choices(limits, fill, 0).generate(places, storage=True)
    assert {
        row.op.buffers: memory.trf
        for row in candidates
        if (memory := Pipeline((row,), 2, limits).memory())
    } == ({1: size, 2: 65536} if size == 32768 else {1: size})


def test_shift_roundtrip() -> None:
    expr = mp.Shift(axis=mp.At(index=7), offset=-2)
    assert mp.parse("m![At(7) - Shift(2)]") == Ok(expr)
    assert not hasattr(mp, "render")


def test_shift_capacity() -> None:
    limits = Limits(Machine())
    x = Tensor[Undecided](
        id="x",
        axes={"k": 32768},
        dtype=mp.Scalar.F8E4M3,
        memory=MemorySpace.DM,
        space=None,
        partitions=(Partition(),),
    )
    reg = x.model_copy(update={"id": "r", "memory": MemorySpace.TRF})
    fill = Op[Undecided](
        id="load",
        kind=Kind.TRANSFER,
        inputs=("x",),
        outputs=("r",),
        dtype=x.dtype,
        reduce_axes=(),
        method=Method.SUB,
        sequence=mp.Shift(axis=mp.At(index=0), offset=-1),
    )
    places = {t.id: limits.places(t) for t in (x, reg)}
    row = next(Choices(limits, fill, 0).generate(places))
    cycle = cycle_of(Pipeline((row,), 3, limits))
    assert cycle
    (pool,) = cycle.registers
    assert pool.fits({"load": 2})
    assert not pool.fits({"load": 3})


def test_peer_routes() -> None:
    one = mp.Broadcast(size=1)

    def at(i: int) -> Layout:
        return Layout(
            chip=mp.At(index=i),
            cluster=one,
            slice=one,
            lane=one,
            element=mp.Symbol(symbol="x", size=128),
        )

    edge = Boundary("a", mp.Scalar.BF16, {"x": 128}, 256)
    assert set(edge.routes(at(0), at(1), Machine(chips=2))) == {Method.PDMA, Method.TDMA}
    assert edge.routes(at(0), at(0), Machine()) == {Method.IDENTITY: ()}


def test_remote_payload() -> None:
    axes = {"a": 4, "b": 4, "k": 128}
    limits = Limits(Machine(chips=4))
    src = limits.partition(axes, Partition(chip={"a": 4}))
    dst = limits.partition(axes, Partition(chip={"b": 4}))
    assert src and dst
    (link,) = Boundary("x", mp.Scalar.BF16, axes, 4096).routes(src, dst, limits.machine)[
        Method.PDMA
    ]
    assert isinstance(link, work.Link) and link.bytes_count == 768
    replica = limits.partition(axes, Partition())
    assert replica
    edge = Boundary("x", mp.Scalar.BF16, axes, 4096)
    (gather,) = edge.routes(src, replica, limits.machine)[Method.PDMA]
    assert isinstance(gather, work.Link) and gather.kind == work.LinkKind.ALL_GATHER
    assert gather.bytes_count == 3072
    assert edge.routes(replica, src, limits.machine) == {Method.IDENTITY: ()}


def test_alignment() -> None:
    t = Tensor[Undecided](
        id="x", axes={"k": 3}, dtype=mp.Scalar.BF16, memory=MemorySpace.DM, space=None
    )
    with pytest.raises(PlanError):
        Limits(Machine()).places(t)


def test_distributed_axes() -> None:
    t = Tensor[Undecided](
        id="x", axes={"m": 16, "n": 1024}, dtype=mp.Scalar.BF16, memory=MemorySpace.DM, space=None
    )
    places = Limits(Machine()).places(t)
    assert any(p.space.slice.axes() == {"m", "n"} and p.slices == 512 for p in places)
    assert {p.space.slice.allocated(t.axes) for p in places} == {64, 128, 256}


def test_lane_order() -> None:
    axes = {"k": 2560, "d": 128}
    layout = Limits(Machine()).partition(axes, Partition(slice={"_": 8, "k": 32}, lane={"k": 8}))
    assert layout and mp.to_factors(layout.lane, axes) == (mp.Factor("k", 1, 8),)
    assert mp.to_factors(layout.element, axes) == (mp.Factor("k", 8, 10), mp.Factor("d", 1, 128))


def test_chip_padding_rejected_and_broadcast_accepted() -> None:
    axes = {"a": 128, "b": 64}
    limits = Limits(Machine(chips=4))
    tensor = Tensor[Undecided](
        id="w", axes=axes, dtype=mp.Scalar.BF16, memory=MemorySpace.HBM, space=None
    )
    one = mp.Broadcast(size=1)
    elem = mp.factors_to_mapping([mp.Factor("a", 1, 128), mp.Factor("b", 1, 64)], axes)
    padded_chip = Layout(
        chip=mp.Padding(inner=one, padding=4), cluster=one, slice=one, lane=one, element=elem
    )
    assert not limits.is_legal(Placement(tensor, MemorySpace.HBM, padded_chip))
    replicated = limits.partition(axes, Partition(chip={"_": 4}))
    assert replicated and replicated.chip == mp.Broadcast(size=4)
    assert limits.is_legal(Placement(tensor, MemorySpace.HBM, replicated))
    sharded = limits.partition(axes, Partition(chip={"a": 4}))
    assert sharded and sharded.chip == mp.Stride(inner=mp.Symbol(symbol="a", size=128), stride=32)
    assert mp.to_factors(sharded.element, axes) == (mp.Factor("a", 1, 32), mp.Factor("b", 1, 64))
    assert limits.is_legal(Placement(tensor, MemorySpace.HBM, sharded))


def test_trf_half_pe_packet_boundary_rejected() -> None:
    limits = Limits(Machine())
    one = mp.Broadcast(size=1)
    bad_tensor = Tensor[Undecided](
        id="y",
        axes={"hf": 2, "cols": 112},
        dtype=mp.Scalar.BF16,
        memory=MemorySpace.TRF,
        space=None,
    )
    bad_elem = mp.Pair(
        left=mp.Symbol(symbol="hf", size=2), right=mp.Symbol(symbol="cols", size=112)
    )
    bad_layout = Layout(chip=one, cluster=one, slice=one, lane=one, element=bad_elem)
    assert not limits.legal_contraction(
        Placement(bad_tensor, MemorySpace.TRF, bad_layout), ("hf", "cols")
    )

    ok_tensor = Tensor[Undecided](
        id="y_flat", axes={"sm": 224}, dtype=mp.Scalar.BF16, memory=MemorySpace.TRF, space=None
    )
    ok_layout = Layout(
        chip=one, cluster=one, slice=one, lane=one, element=mp.Symbol(symbol="sm", size=224)
    )
    assert limits.legal_contraction(Placement(ok_tensor, MemorySpace.TRF, ok_layout), ("sm",))


def test_dm_padded_slice_pair_rejected() -> None:
    limits = Limits(Machine())
    one = mp.Broadcast(size=1)
    bad_tensor = Tensor[Undecided](
        id="x",
        axes={"fold": 2, "four": 4, "w": 32},
        dtype=mp.Scalar.BF16,
        memory=MemorySpace.DM,
        space=None,
    )
    bad_pair = mp.Pair(
        left=mp.Symbol(symbol="fold", size=2), right=mp.Symbol(symbol="four", size=4)
    )
    bad_slice = mp.Padding(inner=bad_pair, padding=64)
    bad_layout = Layout(
        chip=one, cluster=one, slice=bad_slice, lane=one, element=mp.Symbol(symbol="w", size=32)
    )
    assert not limits.is_legal(Placement(bad_tensor, MemorySpace.DM, bad_layout))

    ok_tensor = Tensor[Undecided](
        id="x_single",
        axes={"eight": 8, "w": 32},
        dtype=mp.Scalar.BF16,
        memory=MemorySpace.DM,
        space=None,
    )
    ok_slice = mp.Padding(inner=mp.Symbol(symbol="eight", size=8), padding=64)
    ok_layout = Layout(
        chip=one, cluster=one, slice=ok_slice, lane=one, element=mp.Symbol(symbol="w", size=32)
    )
    assert limits.is_legal(Placement(ok_tensor, MemorySpace.DM, ok_layout))
