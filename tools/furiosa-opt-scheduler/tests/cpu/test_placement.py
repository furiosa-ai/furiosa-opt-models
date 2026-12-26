import pytest

from furiosa_opt_scheduler.cost.transfer_synth import Boundary
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.plan import Layout, Method, Partition, PlanError, Tensor, Undecided
from furiosa_opt_scheduler.ir.work import MemorySpace
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Ok
from furiosa_opt_scheduler.search.space.legality import Limits


@pytest.mark.parametrize(
    ("memory", "limit"),
    [(MemorySpace.TRF, 32768), (MemorySpace.VRF, 8192), (MemorySpace.DM, 458752)],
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


def test_shift_roundtrip() -> None:
    expr = mp.Shift(axis=mp.At(index=7), offset=-2)
    assert mp.parse(mp.render(expr)) == Ok(expr)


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
