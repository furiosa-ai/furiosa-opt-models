import json

import pytest
from pydantic import JsonValue, ValidationError

from furiosa_opt_scheduler.cost.logical import Floor
from furiosa_opt_scheduler.cost.transfer_synth import Boundary
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir.graph import Graph
from furiosa_opt_scheduler.ir.plan import Layout, Method, Partition
from furiosa_opt_scheduler.ir.work import Link, LinkKind
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.optimization.csp.benders import SearchError
from furiosa_opt_scheduler.search.certificate import Certificate
from furiosa_opt_scheduler.search.solve import solve
from furiosa_opt_scheduler.search.space.legality import Limits
from furiosa_opt_scheduler.search.synthesis import Search


@pytest.mark.parametrize("mapping", ["Window", "Gather", "Write"])
@pytest.mark.parametrize("size", [512, 1048576])
def test_remote_indexing(mapping: str, size: int) -> None:
    limits = Limits(Machine(chips=2))
    table = limits.partition(dict(N=size), Partition())
    view = limits.partition(dict(M=512), Partition(slice={"M": 64}))
    assert table and view
    remote = table.model_copy(update={"chip": mp.At(index=0)})
    local = view.model_copy(update={"chip": mp.At(index=1)})
    tensors = [
        dict(id="x", axes=["N"], dtype="bf16", memory="Hbm", space=remote.model_dump(mode="json")),
        dict(id="y", axes=["M"], dtype="bf16", memory="Dm", space=local.model_dump(mode="json")),
    ]
    src, dst = ("y", "x") if mapping == "Write" else ("x", "y")
    op = dict(
        id="move",
        kind="Contramap",
        mapping="Window",
        windows=dict(x="y"),
        inputs=[src],
        outputs=[dst],
        dtype="bf16",
    )
    if mapping == "Gather":
        tensors.append(dict(tensors[1], id="idx"))
        op = dict(
            id="move",
            kind="FlatMap",
            mapping="Gather",
            inputs=[src, "idx"],
            outputs=[dst],
            dtype="bf16",
        )
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=2, axes=dict(M=512, N=size), tensors=tensors, ops=[op]))
    )
    with pytest.raises(SearchError):
        solve(graph)


def test_optional_transfer() -> None:
    tensors = [dict(id=n, axes=["M"], dtype="bf16") for n in "xty"]
    ops = [
        dict(id=i, kind="Contramap", mapping="Transfer", inputs=[s], outputs=[d], dtype="bf16")
        for i, s, d in ("axt", "bty")
    ]
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=1, axes=dict(M=512), tensors=tensors, ops=ops))
    )
    assert Floor.of(graph.bind({})).us == 0
    assert Search(graph, {}, Limits(Machine(chips=1)), {}).winner(1)
    result = solve(graph)
    assert isinstance(result, Certificate) and result.proof.upper_us == 0
    Certificate.model_validate_json(result.model_dump_json()).verify(graph)


@pytest.mark.parametrize("mapping", ["Window", "Gather", "Transfer"])
def test_move_work(mapping: str) -> None:
    table = "M" if mapping == "Transfer" else "N"
    axes = dict(M=512) if table == "M" else dict(M=512, N=1048576)
    tensors = [
        dict(id="x", axes=[table], dtype="bf16"),
        dict(id="y", axes=["M"], memory="Dm", dtype="bf16"),
    ]
    op = dict(
        id="move",
        kind="Contramap",
        mapping=mapping,
        inputs=["x"],
        outputs=["y"],
        dtype="bf16",
        linear=65536,
        sfu=2,
    )
    if mapping == "Window":
        op = dict(op, windows=dict(x="y"))
    if mapping == "Gather":
        tensors.append(dict(tensors[1], id="idx"))
        op.update(kind="FlatMap", inputs=["x", "idx"])
    with pytest.raises(ValidationError, match="compute"):
        Graph.model_validate_json(json.dumps(dict(chips=1, axes=axes, tensors=tensors, ops=[op])))


@pytest.mark.parametrize("transfer", [True, False])
def test_replica_remap(transfer: bool) -> None:
    limits = Limits(Machine(chips=2))
    axes = dict(M=512, K=512)
    src = limits.partition(axes, Partition(slice={"K": 64}))
    dst = limits.partition(axes, Partition(chip={"M": 2}, slice={"M": 64}))
    assert src and dst
    tensors = [
        dict(
            id=n,
            axes=list(axes),
            memory="Dm",
            dtype="bf16",
            space=(src if n == "x" else dst).model_dump(mode="json"),
        )
        for n in ("xy" if transfer else "xwy")
    ]
    op = (
        dict(
            id="copy",
            kind="Contramap",
            mapping="Transfer",
            inputs=["x"],
            outputs=["y"],
            dtype="bf16",
        )
        if transfer
        else dict(id="add", kind="ZipWith", inputs=["x", "w"], outputs=["y"], dtype="bf16")
    )
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=2, axes=axes, tensors=tensors, ops=[op]))
    )
    with pytest.raises(SearchError):
        solve(graph)


AXES = dict(M=1024, K=1024, B=64)
LOCAL = {"B": 64}


def links(src: Partition | Layout, dst: Partition | Layout) -> list[Link]:
    machine = Machine(chips=4)
    limits = Limits(machine)
    a, b = (limits.partition(AXES, p) if isinstance(p, Partition) else p for p in (src, dst))
    assert a and b
    boundary = Boundary("x", mp.Scalar.BF16, AXES, 2 * 1024 * 1024 * 64)
    routes = boundary.routes(a, b, machine)
    assert Method.IDENTITY not in routes
    return [item for items in routes.values() for item in items if isinstance(item, Link)]


@pytest.mark.parametrize(
    "src,dst,kind,share",
    [
        ({"M": 4}, {"K": 4}, LinkKind.ALL_TO_ALL, 3 / 16),
        ({"M": 4}, {}, LinkKind.ALL_GATHER, 3 / 4),
        ({"M": 2, "_": 2}, {"K": 2, "_": 2}, None, 0),
        ({"M": 2, "_": 2}, {"K": 4}, None, 0),
        ({"M": 4}, {"K": 2, "_": 2}, None, 0),
        ({"M": 2, "_": 2}, {}, None, 0),
    ],
)
def test_chip_replicas(
    src: dict[str, int], dst: dict[str, int], kind: LinkKind | None, share: float
) -> None:
    """Collectives span every chip; partial replicas need a subgroup exchange."""
    found = links(Partition(chip=src, slice=LOCAL), Partition(chip=dst, slice=LOCAL))
    assert {(item.kind, item.bytes_count) for item in found} == (
        {(kind, 2 * 1024 * 1024 * 64 * share)} if kind else set()
    )


@pytest.mark.parametrize("chip", [{"K": 2, "_": 2}, {}])
def test_subgroup_exchange(chip: dict[str, int]) -> None:
    axes = dict(M=1024, K=1024)
    limits = Limits(Machine(chips=4))
    parts = dict(x={"M": 2, "_": 2}, y=chip)
    tensors: list[dict[str, str | list[str] | dict[str, JsonValue]]] = []
    for name, part in parts.items():
        space = limits.partition(axes, Partition(chip=part, slice={"K": 64}))
        assert space
        layout = space.model_dump(mode="json")
        tensors.append(dict(id=name, axes=list(axes), memory="Dm", dtype="bf16", space=layout))
    op = dict(id="copy", kind="Contramap", mapping="Transfer", dtype="bf16")
    ops = [op | dict(inputs=["x"], outputs=["y"])]
    graph = Graph.model_validate_json(
        json.dumps(dict(chips=4, axes=axes, tensors=tensors, ops=ops))
    )
    with pytest.raises(SearchError):
        solve(graph)


@pytest.mark.parametrize("chip", [{"K": 4}, {}])
@pytest.mark.parametrize(
    "local",
    [
        Partition(slice={"K": 64}),
        Partition(cluster={"K": 2}, slice=LOCAL),
        Partition(slice=LOCAL, lane={"K": 8}),
    ],
)
def test_chip_remap(chip: dict[str, int], local: Partition) -> None:
    """A link does not also move data between slices, clusters or lanes."""
    remote = local.model_copy(update={"chip": chip})
    assert not links(Partition(chip={"M": 4}, slice=LOCAL), remote)


@pytest.mark.parametrize("chip", [{"M": 4}, {"M": 2, "_": 2}])
def test_root_gather(chip: dict[str, int]) -> None:
    """One root receives every shard that it does not already hold."""
    space = Limits(Machine(chips=4)).partition(AXES, Partition(slice=LOCAL))
    assert space
    root = space.model_copy(update={"chip": mp.At(index=0)})
    volumes = {item.bytes_count for item in links(Partition(chip=chip, slice=LOCAL), root)}
    assert volumes == ({2 * 1024 * 1024 * 64 * 3 // 4} if "_" not in chip else set())
