"""The GPU instance's connectors against a producer that is a byte array: which prompts a producer
keeps, and how a consumer reads one into vLLM's blocks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

torch = pytest.importorskip("torch")
_ = pytest.importorskip("vllm")

from vllm.v1.request import RequestStatus  # noqa: E402

from furiosa_opt_kvlink import consumer, producer  # noqa: E402
from furiosa_opt_kvlink.layout import Copy, Geometry  # noqa: E402

pytestmark = pytest.mark.cpu

HEADS, WIDTH, SPAN = 2, 4, 16
# A position of a layer: its key then its value, BF16.
ROW = 2 * HEADS * WIDTH * 2
PAGE = SPAN * ROW
BLOCKS = 4


def finished(parameters: dict[str, Any] | None, status: Any = None) -> Any:
    return SimpleNamespace(
        request_id="prompt-1",
        kv_transfer_params=parameters,
        num_prompt_tokens=40,
        status=RequestStatus.FINISHED_LENGTH_CAPPED if status is None else status,
    )


@pytest.fixture
def producing() -> Any:
    connector = object.__new__(producer.RNGDProducerConnector)
    connector._finished, connector._spans = [], [SPAN]  # pyright: ignore[reportPrivateUsage]
    connector._host, connector._port = "10.0.0.1", 20500  # pyright: ignore[reportPrivateUsage]
    return connector


def test_producer_keeps_a_prompt_its_request_asked_to_decode_elsewhere(producing: Any) -> None:
    kept, parameters = producing.request_finished_all_groups(
        finished({"do_remote_decode": True}), ([5, 6, 7],)
    )
    assert kept
    assert parameters == {
        "do_remote_prefill": True,
        "do_remote_decode": False,
        "remote_request_id": "prompt-1",
        "remote_host": "10.0.0.1",
        "remote_port": 20500,
        "remote_num_tokens": 40,
        "remote_held_from": 0,
    }
    assert [held.request for held in producing._finished] == ["prompt-1"]


@pytest.mark.parametrize("parameters", [None, {}, {"do_remote_decode": False}])
def test_producer_frees_a_request_that_asked_for_no_remote_decode(
    producing: Any, parameters: dict[str, Any] | None
) -> None:
    # Its blocks would otherwise wait a whole lease for a consumer that never comes.
    assert producing.request_finished_all_groups(finished(parameters), ([5, 6, 7],)) == (
        False,
        None,
    )
    assert producing._finished == []


def test_producer_frees_a_request_that_did_not_finish(producing: Any) -> None:
    aborted = finished({"do_remote_decode": True}, RequestStatus.FINISHED_ABORTED)
    assert producing.request_finished_all_groups(aborted, ([5, 6, 7],)) == (False, None)


class Memory:
    """A producer's regions, and the link and side channel a consumer reads them through."""

    def __init__(self, regions: dict[int, bytearray], held: dict[str, Any]) -> None:
        self.regions = regions
        self.held = held
        self.link = self
        self.asked: list[str] = []
        self.reads: list[int] = []
        self.staged: Any = None
        self.sources: list[consumer.Source] = []

    def stage(self, size: int) -> tuple[Any, Any]:
        self.staged = SimpleNamespace(_bytes=torch.zeros(size, dtype=torch.uint8), device=0)
        return self.staged, object()

    def read(self, local: object, region: int, copies: list[Copy], timeout: float) -> int:
        self.reads.append(region)
        for copy in copies:
            data = self.regions[region][copy.target : copy.target + copy.length]
            assert len(data) == copy.length, "a copy lies outside its region"
            self.staged._bytes[copy.source : copy.source + copy.length] = torch.frombuffer(
                data, dtype=torch.uint8
            )
        return sum(copy.length for copy in copies)

    def ask(self, message: dict[str, Any]) -> dict[str, Any]:
        self.asked.append(message["kind"])
        return self.held if message["kind"] == "fetch" else {"kind": "released"}


def test_consumer_reads_each_layer_from_its_region_and_waits_for_the_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waited: list[int] = []
    monkeypatch.setattr(torch.cuda, "synchronize", waited.append)
    positions = 20
    # What the producer cached: [layer, position, key | value, head, width].
    rows = torch.arange(2 * 24 * 2 * HEADS * WIDTH, dtype=torch.float32).view(
        2, 24, 2, HEADS, WIDTH
    )
    rows = (rows % 251 - 125).to(torch.bfloat16)
    # The prompt lies in the producer's blocks 3 then 1; layer 0 starts 96 bytes into region 11,
    # layer 1 at the start of region 22.
    theirs, starts, regions = [3, 1], [96, 0], [11, 22]
    memory = {11: bytearray(96 + BLOCKS * PAGE), 22: bytearray(BLOCKS * PAGE)}
    for layer in range(2):
        for index, block in enumerate(theirs):
            held = rows[layer, index * SPAN :][:SPAN].contiguous().view(torch.uint8).flatten()
            start = starts[layer] + block * PAGE
            memory[regions[layer]][start : start + held.numel()] = bytes(held.tolist())
    session = Memory(
        memory, {"kind": "held", "positions": 24, "groups": [{"skip": 0, "blocks": theirs}]}
    )
    session.sources = [
        consumer.Source(
            Geometry(layers=2, layer_bytes=BLOCKS * PAGE, page=PAGE, block=SPAN),
            [0, 1],
            starts,
            regions,
            "bf16",
            [],
        )
    ]
    connector = object.__new__(consumer.RNGDConsumerConnector)
    caches = {
        layer: torch.zeros(8, HEADS, SPAN, 2 * WIDTH, dtype=torch.bfloat16) for layer in (0, 1)
    }
    connector._layers, connector._groups = caches, [[0, 1]]  # pyright: ignore[reportPrivateUsage]
    connector._timeout, connector._codes = 1.0, None  # pyright: ignore[reportPrivateUsage]
    ours = [6, 2]
    fetch = consumer.Fetch("local-1", "prompt-1", "10.0.0.2", 20500, 0, positions, [ours])

    connector._pull(cast("Any", session), fetch)  # pyright: ignore[reportPrivateUsage]

    assert session.reads == [11, 22]
    for layer in range(2):
        for position in range(positions):
            block, slot = ours[position // SPAN], position % SPAN
            found = caches[layer][block, :, slot]
            assert torch.equal(found[:, :WIDTH], rows[layer, position, 0])
            assert torch.equal(found[:, WIDTH:], rows[layer, position, 1])
        # Nothing past the load's last position, nor in another block.
        assert not caches[layer][ours[1], :, positions % SPAN :].any()
        assert not caches[layer][[0, 1, 3, 4, 5, 7]].any()
    # The blocks hold the rows before the producer is told and the load is reported.
    assert waited == [0]
    assert session.asked == ["fetch", "release"]


def test_consumer_waits_for_the_copies_of_a_load_that_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waited: list[int] = []
    monkeypatch.setattr(torch.cuda, "synchronize", waited.append)
    session = Memory(
        {11: bytearray(BLOCKS * PAGE)},
        {"kind": "held", "positions": 24, "groups": [{"skip": 0, "blocks": [0, 1]}]},
    )
    geometry = Geometry(layers=1, layer_bytes=BLOCKS * PAGE, page=PAGE, block=SPAN)
    session.sources = [consumer.Source(geometry, [0], [0], [11], "f64", [])]
    connector = object.__new__(consumer.RNGDConsumerConnector)
    caches = {0: torch.zeros(8, HEADS, SPAN, 2 * WIDTH, dtype=torch.bfloat16)}
    connector._layers, connector._groups = caches, [[0]]  # pyright: ignore[reportPrivateUsage]
    connector._timeout, connector._codes = 1.0, None  # pyright: ignore[reportPrivateUsage]
    fetch = consumer.Fetch("local-1", "prompt-1", "10.0.0.2", 20500, 0, 20, [[6, 2]])
    with pytest.raises(NotImplementedError, match="f64"):
        connector._pull(cast("Any", session), fetch)  # pyright: ignore[reportPrivateUsage]
    # The next load reads into the same staging buffer.
    assert waited == [0]


def test_session_gives_back_the_staging_buffer_it_outgrew(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class Link:
        def register(self, dmabuf: int, length: int) -> str:
            events.append(f"register {length}")
            return f"region {length}"

        def deregister(self, region: str) -> None:
            events.append(f"deregister {region}")

    def stage(gpu: object, size: int) -> Any:
        events.append(f"stage {size}")
        return SimpleNamespace(size=size, device=0, pointer=0)

    monkeypatch.setattr(consumer, "Stage", stage)
    monkeypatch.setattr(consumer.cuda, "export", lambda device, pointer, size: -1)
    monkeypatch.setattr(consumer.os, "close", lambda descriptor: None)
    session = object.__new__(consumer.Session)
    session.link, session._gpu = cast("Any", Link()), None  # pyright: ignore[reportPrivateUsage]
    session._stage = session._local = None  # pyright: ignore[reportPrivateUsage]

    assert session.stage(100)[1] == "region 100"
    # A buffer that holds the load is the one already registered.
    assert session.stage(60)[1] == "region 100"
    assert session.stage(200)[1] == "region 200"
    assert events == [
        "stage 100",
        "register 100",
        # The region first: the NIC keeps the memory as long as it is registered.
        "deregister region 100",
        "stage 200",
        "register 200",
    ]
