"""How the transfer connector's worker side maps the engine cache to memory regions, against a
cache of made-up addresses and a chip that exports descriptors of `/dev/null`."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, cast

import pytest

from furiosa_opt_kvlink import npu
from furiosa_opt_vllm.kvlink import receive

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.feature("Disaggregated prefill (GPU and RNGD over RDMA)"),
]

BLOCKS = 4
PAGE = 64
SIZE = BLOCKS * PAGE


@dataclass
class Buffer:
    addr: int
    size: int = SIZE

    def __len__(self) -> int:
        return self.size


@dataclass
class Pool:
    bytes: int = PAGE


@dataclass
class Entry:
    layers: range
    pool: int = 0
    window: int | None = None


@dataclass
class Spec:
    groups: list[Entry]
    pools: list[Pool] = field(default_factory=lambda: [Pool()])


@dataclass
class Cache:
    spec: Spec
    layers: list[Buffer]
    blocks: int = BLOCKS


def cache(groups: list[Entry], addresses: list[int]) -> Any:
    return Cache(Spec(groups), [Buffer(address) for address in addresses])


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int]]:
    """The ranges the chip exported, each with the descriptor that stands for its dma-buf."""
    ranges: list[tuple[int, int, int]] = []

    def export(chip: int, address: int, size: int) -> npu.Exported:
        if address < 0:
            raise OSError("the driver refuses the range")
        start = address - address % npu.PAGE
        descriptor = os.open(os.devnull, os.O_RDONLY)
        ranges.append((address, size, descriptor))
        end = -(-(address + size) // npu.PAGE) * npu.PAGE
        return npu.Exported(descriptor, address - start, end - start)

    monkeypatch.setattr(npu, "export", export)
    return ranges


def is_open(descriptor: int) -> bool:
    try:
        _ = os.fstat(descriptor)
    except OSError:
        return False
    return True


def test_storage_finds_a_group_after_the_groups_before_it() -> None:
    groups = [Entry(range(0, 2)), Entry(range(2, 5)), Entry(range(5, 6))]
    held = cache(groups, [100, 200, 300, 400, 500, 600])
    found = [[layer.addr for layer in receive.storage(held, index)] for index in range(3)]
    assert found == [[100, 200], [300, 400, 500], [600]]


def test_storage_refuses_a_cache_that_lists_other_layers_than_its_groups() -> None:
    held = cache([Entry(range(0, 2)), Entry(range(2, 4))], [100, 200, 300])
    with pytest.raises(NotImplementedError, match="other layers"):
        _ = receive.storage(held, 1)


def test_receiver_exports_each_group_from_its_own_layers(
    exported: list[tuple[int, int, int]],
) -> None:
    base = 1 << 20
    # Two groups whose layers interleave in device memory, with a gap before the last layer.
    groups = [Entry(range(0, 2)), Entry(range(2, 4), window=1024)]
    addresses = [base, base + 2 * SIZE, base + SIZE, base + 16 * SIZE]
    receiver = receive.Receiver(cache(groups, addresses), 0, 16, "fake0", 1.0)
    try:
        first, second = receiver.groups
        assert (first.layers, second.layers) == ([0, 1], [2, 3])
        assert (first.window, second.window) == (None, 1024)
        # A run of back-to-back layers is one export; no export spans another group's layer or
        # the gap.
        assert [(address, size) for address, size, _ in exported] == [
            (base, SIZE),
            (base + 2 * SIZE, SIZE),
            (base + SIZE, SIZE),
            (base + 16 * SIZE, SIZE),
        ]
        assert (first.owners, second.owners) == ([0, 1], [0, 1])
        # A layer starts where its address lies in the whole pages of its export.
        for group, places in ((first, addresses[:2]), (second, addresses[2:])):
            assert group.starts == [address % npu.PAGE for address in places]
            assert len(group.exports) == 2
        assert all(is_open(descriptor) for _, _, descriptor in exported)
    finally:
        receiver.shutdown()
    assert not any(is_open(descriptor) for _, _, descriptor in exported)


def test_receiver_joins_consecutive_layers_in_one_export(
    exported: list[tuple[int, int, int]],
) -> None:
    base = (1 << 20) + 128
    receiver = receive.Receiver(
        cache([Entry(range(0, 3))], [base + SIZE, base, base + 2 * SIZE]), 0, 16, "fake0", 1.0
    )
    try:
        (group,) = receiver.groups
        assert [(address, size) for address, size, _ in exported] == [(base, 3 * SIZE)]
        assert group.owners == [0, 0, 0]
        assert group.starts == [128 + SIZE, 128, 128 + 2 * SIZE]
    finally:
        receiver.shutdown()


def test_receiver_that_fails_to_export_closes_what_it_exported(
    exported: list[tuple[int, int, int]],
) -> None:
    held = cache([Entry(range(0, 1)), Entry(range(1, 2))], [1 << 20, -SIZE])
    with pytest.raises(OSError, match="refuses"):
        _ = receive.Receiver(held, 0, 16, "fake0", 1.0)
    assert len(exported) == 1
    assert not is_open(exported[0][2])


def test_group_describes_each_layer_by_the_region_of_its_export(
    exported: list[tuple[int, int, int]],
) -> None:
    class Link:
        def __init__(self) -> None:
            self.registered: list[tuple[int, int]] = []

        def register(self, dmabuf: int, length: int) -> Any:
            self.registered.append((dmabuf, length))
            return type("Region", (), {"remote": 700 + len(self.registered)})()

    base = 1 << 20
    receiver = receive.Receiver(
        cache([Entry(range(0, 3))], [base + 8 * SIZE, base, base + SIZE]), 0, 16, "fake0", 1.0
    )
    try:
        link = Link()
        described = receiver.groups[0].describe(cast("Any", link))
        assert link.registered == [(descriptor, npu.PAGE) for _, _, descriptor in exported]
        # Layers 1 and 2 share the first export; layer 0 lies in the second.
        assert described["regions"] == [702, 701, 701]
        assert described["starts"] == [8 * SIZE % npu.PAGE, 0, SIZE]
        assert (described["layers"], described["layer_bytes"]) == ([0, 1, 2], SIZE)
        assert (described["page"], described["block"]) == (PAGE, 16)
    finally:
        receiver.shutdown()
