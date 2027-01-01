"""vLLM's scheduler and the plugin's runner over a stand-in engine, whose calls keep each token's
bytes in the caches and select a token by what the caches hold: a wrong block, position, state or
transfer changes a token."""

from __future__ import annotations

import gc
import random
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast, final

import numpy as np
import pytest
from numpy.typing import NDArray
from vllm import SamplingParams
from vllm.config import KVTransferConfig, ModelConfig
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    kv_transfer_state,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.cpu.kv_connector import NO_OP_KV_CONNECTOR

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder import cache, inputs
from furiosa_opt_vllm.decoder import causal as decoder_causal
from furiosa_opt_vllm.decoder import config as decoder_config
from furiosa_opt_vllm.decoder import runner as decoder_runner
from furiosa_opt_vllm.decoder.cache import LAYOUTS, offload
from furiosa_opt_vllm.decoder.causal import Causal
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.runner import Loaded
from furiosa_opt_vllm.decoder.sampling import Sampling
from furiosa_opt_vllm.decoder.scheduler import AsyncScheduler

if TYPE_CHECKING:
    from furiosa_opt_vllm.checkpoint import Source
    from furiosa_opt_vllm.decoder.config import Root

VOCABULARY = 997
BLOCK = 16
# The bytes of a block of one layer of the served checkpoint's keys and values.
PAGE = BLOCK * 8 * 128 * 2 * 2
# The positions the windowed cache's rows read.
WIDTH = 40
STATE = 64

FULL = engine.decoder.cache.Spec.Paged([0, 1], BLOCK, PAGE)
SLIDING = engine.decoder.cache.Spec.Paged(
    [2], BLOCK, PAGE, engine.decoder.cache.Window.Sliding(WIDTH)
)
CHUNKED = engine.decoder.cache.Spec.Paged([3], BLOCK, PAGE, engine.decoder.cache.Window.Chunked(32))
RECURRENT = engine.decoder.cache.Spec.Recurrent([4, 5], STATE)


@final
class Memory:
    """Device memory: one array of `[entries, entry_bytes]` bytes a chip."""

    def __init__(self, chips: list[NDArray[np.uint8]]) -> None:
        self.chips = chips

    def __len__(self) -> int:
        return len(self.chips[0])

    def __getitem__(self, rows: slice) -> Memory:
        return Memory([chip[rows] for chip in self.chips])


@final
class Pages:
    """Where the blocks of `layers` lie, each a `Memory` and the bytes of its page."""

    def __init__(self, layers: Sequence[tuple[Memory, int]]) -> None:
        self.layers = layers

    def __len__(self) -> int:
        return sum(page * len(memory.chips) for memory, page in self.layers)

    def parts(self, block: int) -> list[NDArray[np.uint8]]:
        """The bytes of `block` in each layer on each chip in turn."""
        chips = range(len(self.layers[0][0].chips))
        return [memory.chips[chip][block] for chip in chips for memory, _ in self.layers]


@final
class Device:
    """A device of `chips` chips, which counts the copies from the host's token IDs."""

    def __init__(self, chips: int, available: int) -> None:
        self.placement = SimpleNamespace(chips=list(range(chips)))
        self.available = self.capacity = available
        self.uploads = 0
        self.bulk: list[bool] = []

    def copy(self, pairs: Sequence[tuple[Memory | Tensor, Memory | Tensor]]) -> None:
        for source, target in pairs:
            if isinstance(source, Memory) and isinstance(target, Memory):
                for src, dst in zip(source.chips, target.chips, strict=True):
                    dst[:] = src
            elif isinstance(source, Tensor) and isinstance(target, Tensor):
                target.buffer[:] = source.buffer
            else:
                raise TypeError((type(source), type(target)))

    def to_host(
        self, pairs: Sequence[tuple[tuple[Pages, int], HostTensor]], *, bulk: bool = False
    ) -> SimpleNamespace:
        for (pages, block), host in pairs:
            held = b"".join(chip.tobytes() for chip in pages.parts(block))
            host.numpy()[:] = np.frombuffer(held, dtype=np.uint8)
        return self.submitted(bulk)

    def to_device(
        self, pairs: Sequence[tuple[HostTensor, tuple[Pages, int]]], *, bulk: bool = False
    ) -> SimpleNamespace:
        for host, (pages, block) in pairs:
            held = host.numpy()
            for part in pages.parts(block):
                part[:], held = held[: len(part)], held[len(part) :]
        return self.submitted(bulk)

    def submitted(self, bulk: bool) -> SimpleNamespace:
        self.bulk.append(bulk)
        return SimpleNamespace(done=lambda: True, wait=lambda: None)


@final
class HostTensor:
    """A host uint8 buffer with zero-copy slicing and file I/O for `Tensor[host.Dram]`."""

    def __init__(self, view: memoryview) -> None:
        self.view = view

    @property
    def nbytes(self) -> int:
        return len(self.view)

    def __getitem__(self, rows: slice) -> HostTensor:
        return HostTensor(self.view[rows])

    def numpy(self) -> NDArray[np.uint8]:
        return np.frombuffer(self.view, dtype=np.uint8)

    def read_from_file(self, path: str | Path, offset: int, size: int) -> None:
        with open(path, "rb") as file:
            _ = file.seek(offset)
            data = file.read(size)
        if len(data) != size:
            raise OSError(f"short read: {len(data)} < {size}")
        self.view[:] = data

    def write_to_file(self, path: str | Path, offset: int = 0) -> None:
        mode = "r+b" if offset else "wb"
        with open(path, mode) as file:
            if offset:
                _ = file.seek(offset)
            _ = file.write(self.view)


@final
class Tensor:
    """A device tensor of token IDs."""

    def __init__(self, words: NDArray[np.int32]) -> None:
        self.buffer = words
        self.shape = list(words.shape)

    @staticmethod
    def empty(
        shape: list[int], _dtype: str, *, device: Device | None = None
    ) -> HostTensor | Tensor:
        if device is None:
            size = 1
            for dim in shape:
                size *= dim
            return HostTensor(memoryview(bytearray(size)))
        return Tensor(np.zeros(shape, dtype=np.int32))

    @staticmethod
    def from_dlpack(words: NDArray[np.int32]) -> Tensor:
        return Tensor(words.copy())

    def to_device(self, device: Device) -> Tensor:
        device.uploads += 1
        return self

    def to_host(self, _device: Device) -> Tensor:
        return self

    def numpy(self) -> NDArray[np.int32]:
        return self.buffer

    def __getitem__(self, rows: slice) -> Tensor:
        return Tensor(self.buffer[rows])


@final
class Cache:
    """`count` entries of each layer of `spec`, one layer after another."""

    def __init__(self, spec: engine.decoder.cache.Spec, device: Device, count: int) -> None:
        self.spec, self.count = spec, count
        self.layers = [
            Memory([np.zeros((count, spec.entry_bytes), np.uint8) for _ in device.placement.chips])
            for _ in spec.layers
        ]

    def words(self, entry: int) -> list[NDArray[np.int32]]:
        """The words of `entry` in each layer on each chip."""
        return [chip[entry].view(np.int32) for layer in self.layers for chip in layer.chips]


@dataclass
class Row:
    len: int
    past: int
    cache: list[engine.decoder.cache.Table]
    keep: engine.decoder.Keep = field(default_factory=engine.decoder.Keep.Last)
    adapter: None = None
    sampling: None = None


@dataclass
class Metadata:
    """What a call takes beside its input: here its sequences alone."""

    sequences: list[Row]

    def to_device(self, _device: Device) -> Metadata:
        return self


def following(seen: Sequence[int], caches: Sequence[engine.decoder.cache.Spec]) -> int:
    """The token selected after the tokens `seen`, by what a row reads of each of `caches`."""
    total = 0
    for scale, spec in enumerate(caches, start=3):
        match spec:
            case engine.decoder.cache.Spec.Paged(window=engine.decoder.cache.Window.Sliding(width)):
                first = max(0, len(seen) - width)
            case engine.decoder.cache.Spec.Paged(window=engine.decoder.cache.Window.Chunked(width)):
                first = (len(seen) - 1) // width * width
            case _:
                first = 0
        total += scale * sum(at * token for at, token in enumerate(seen[first:], start=first + 1))
    return total % VOCABULARY


@final
class CausalLM:
    """A root whose calls select each kept row's `following` token."""

    def __init__(self, caches: list[engine.decoder.cache.Spec]) -> None:
        self.spec = SimpleNamespace(
            kv_cache="bfloat16",
            window=512,
            rows=64,
            prompt_slots=None,
            cache=caches,
            adapters=None,
        )
        # The input of each call, and whether it is the output of the call before.
        self.calls: list[tuple[Tensor, bool]] = []
        self.last: Tensor | None = None

    def metadata(self, sequences: list[Row], caches: list[Cache]) -> Metadata:
        assert all(len(row.cache) == len(caches) for row in sequences)
        return Metadata(sequences)

    def forward(
        self, _device: Device, tokens: Tensor, metadata: Metadata, caches: list[Cache]
    ) -> Tensor:
        sequences = metadata.sequences
        assert 0 < len(tokens.buffer) == sum(row.len for row in sequences)
        given, kept = iter(tokens.buffer.tolist()), []
        for row in sequences:
            for offset in range(row.len):
                read = self.advance(caches, row, offset, next(given))
                if offset in kept_rows(row):
                    kept.append(read % VOCABULARY)
        self.calls.append((tokens, tokens is self.last))
        self.last = Tensor(np.array(kept, dtype=np.int32))
        return self.last

    def advance(self, caches: list[Cache], row: Row, offset: int, token: int) -> int:
        """Write the row's `token` to each cache; the sum of what the row reads there."""
        position, total = row.past + offset, 0
        for scale, (stored, table) in enumerate(zip(caches, row.cache, strict=True), start=3):
            match table:
                case engine.decoder.cache.Table.Paged(blocks):
                    assert isinstance(stored.spec, engine.decoder.cache.Spec.Paged)
                    size = stored.spec.block_size
                    for layer in stored.words(blocks[position // size]):
                        layer[position % size] = token
                    match stored.spec.window:
                        case engine.decoder.cache.Window.Sliding(width):
                            first = max(0, position + 1 - width)
                        case engine.decoder.cache.Window.Chunked(width):
                            first = position // width * width
                        case _:
                            first = 0
                    for at in range(first, position + 1):
                        assert blocks[at // size] > 0, "a row reads vLLM's null block"
                        held = {int(layer[at % size]) for layer in stored.words(blocks[at // size])}
                        assert len(held) == 1, "the layers and chips hold different tokens"
                        total += scale * (at + 1) * held.pop()
                case engine.decoder.cache.Table.Recurrent([written], read):
                    source = read if offset == 0 else written
                    (state,) = (
                        {(0, 0)}
                        if source is None
                        else {(int(layer[0]), int(layer[1])) for layer in stored.words(source)}
                    )
                    assert state[1] == position, "the state read follows other tokens"
                    summed = (state[0] + (position + 1) * token) % VOCABULARY
                    for layer in stored.words(written):
                        layer[:2] = summed, position + 1
                    total += scale * summed
                case _:
                    raise AssertionError(table)
        return total


def kept_rows(row: Row) -> range:
    """The rows of `row` its call returns."""
    match row.keep:
        case engine.decoder.Keep.Range(start, stop):
            return range(start, stop)
        case engine.decoder.Keep.Nothing():
            return range(0)
        case _:
            return range(row.len - 1, row.len)


@pytest.fixture(autouse=True)
def package(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parts of the engine that hold device memory and run calls, stood in for."""
    held = engine.decoder
    cache_ns = SimpleNamespace(
        Cache=Cache,
        Pages=Pages,
        Role=held.cache.Role,
        Spec=held.cache.Spec,
        Table=held.cache.Table,
        Window=held.cache.Window,
    )

    def identity(ids: Tensor) -> Tensor:
        return ids

    def noop(_config: object) -> None:
        return None

    def host_tier(_chips: int) -> int:
        return 1 << 30

    def verified(_config: object) -> SimpleNamespace:
        return SimpleNamespace(spec=SimpleNamespace(window=40960, cache=[]))

    decoder = SimpleNamespace(
        Cache=Cache,
        Input=SimpleNamespace(ids=identity),
        Keep=held.Keep,
        Sequence=Row,
        cache=cache_ns,
    )
    stand_in = SimpleNamespace(
        CausalLM=CausalLM,
        Classifier=engine.Classifier,
        Decoder=engine.Decoder,
        Tensor=Tensor,
        decoder=decoder,
    )
    for module in (cache, decoder_causal, decoder_runner, offload, inputs):
        monkeypatch.setattr(module, "engine", stand_in)
    monkeypatch.setattr(decoder_config, "verify", verified)
    monkeypatch.setattr(decoder_config, "tier", host_tier)
    # Single-process CPU tests run without initializing vLLM's distributed TP group.
    monkeypatch.setattr(kv_transfer_state, "_sync_engine_id_across_tp", noop)


@dataclass
class Server:
    """One server's scheduler and runner, `depth` steps of it in flight at once."""

    model: CausalLM
    device: Device
    runner: Causal
    scheduler: AsyncScheduler
    depth: int
    pending: deque[tuple[SchedulerOutput, ModelRunnerOutput | AsyncModelRunnerOutput]] = field(
        default_factory=deque
    )
    cached: dict[str, int] = field(default_factory=dict)
    loaded: set[str] = field(default_factory=set)

    def ask(
        self,
        name: str,
        prompt: list[int],
        count: int,
        *,
        extra_args: Mapping[str, object] | None = None,
    ) -> Request:
        request = Request(
            request_id=name,
            prompt_token_ids=prompt,
            sampling_params=SamplingParams(
                temperature=0,
                max_tokens=count,
                ignore_eos=True,
                extra_args=None if extra_args is None else dict(extra_args),
            ),
            pooling_params=None,
            block_hasher=get_request_block_hasher(BLOCK, sha256),
        )
        self.scheduler.add_request(request)
        return request

    def run(self, steps: int = 2000) -> None:
        """Step until every request finished and every transfer ended."""
        for _ in range(steps):
            if not self.scheduler.has_requests() and not self.pending:
                return
            scheduled = self.scheduler.schedule()
            for new in scheduled.scheduled_new_reqs:
                _ = self.cached.setdefault(new.req_id, new.num_computed_tokens)
            output = self.runner.execute_model(scheduled)
            self.pending.append((scheduled, output or self.runner.sample_tokens(None)))
            if len(self.pending) == self.depth or not scheduled.num_scheduled_tokens:
                self.collect()
            if not scheduled.num_scheduled_tokens:
                time.sleep(0.001)
        pytest.fail("the requests never finished")

    def collect(self) -> None:
        while self.pending:
            scheduled, output = self.pending.popleft()
            if isinstance(output, AsyncModelRunnerOutput):
                output = output.get_output()
            if (kv := output.kv_connector_output) is not None and kv.finished_recving:
                self.loaded.update(kv.finished_recving)
            _ = self.scheduler.update_from_output(scheduled, output)
            if len(self.pending) < self.depth - 1 or scheduled.num_scheduled_tokens:
                return

    def expected(self, request: Request) -> list[int]:
        seen = list(request.prompt_token_ids or [])
        for _ in range(request.max_tokens):
            seen.append(following(seen, self.model.spec.cache))
        return seen[request.num_prompt_tokens :]


@pytest.fixture
def serve(served: Path) -> Iterator[Callable[..., Server]]:
    """Starts a server of the caches given it, with `blocks` blocks of each, as vLLM's engine
    does."""

    def start(
        caches: list[engine.decoder.cache.Spec],
        *,
        blocks: int = 256,
        depth: int = 2,
        chips: int = 1,
        enable_prefix_caching: bool = True,
        max_model_len: int = 512,
        max_num_batched_tokens: int = 512,
        tensor_parallel_size: int = 1,
        kv_transfer_config: KVTransferConfig | None = None,
    ) -> Server:
        config = EngineArgs(
            model=str(served),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            max_num_seqs=8,
            gpu_memory_utilization=1.0,
            enable_prefix_caching=enable_prefix_caching,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            tensor_parallel_size=tensor_parallel_size,
            kv_transfer_config=kv_transfer_config,
        ).create_engine_config()
        config.cache_config.kv_cache_layout = LAYOUTS[0]
        # A chip holds its rank's part of each block.
        ranks = config.parallel_config.tensor_parallel_size
        caches = [
            engine.decoder.cache.Spec.Paged(
                spec.layers, spec.block_size, spec.block_bytes // ranks, spec.window
            )
            if isinstance(spec, engine.decoder.cache.Spec.Paged)
            else spec
            for spec in caches
        ]
        model = CausalLM(caches)
        caching = config.cache_config.enable_prefix_caching
        paged_bytes = sum(
            spec.total_entry_bytes
            for spec in caches
            if caching or isinstance(spec, engine.decoder.cache.Spec.Paged)
        )
        states = sum(spec.total_entry_bytes for spec in caches) - paged_bytes
        device = Device(chips, blocks * paged_bytes + 8 * states)
        runner = Causal(config)
        decoder = Decoder(
            cast("Root[engine.host.Storage]", cast("object", model)),
            False,
            {"chips": ranks},
            cast("Source", cast("object", None)),
            cast("engine.Device", cast("object", device)),
            VOCABULARY,
            placed=cast("Root[engine.device.Dram]", cast("object", model)),
        )
        runner.stage = Loaded(decoder, Sampling(), None)
        layers = [runner.get_kv_cache_layer_configs()]
        groups = get_global_kv_cache_groups(config, layers)
        (planned,) = get_kv_cache_configs(config, layers, [runner.available_memory()], groups)
        assert planned.num_blocks == blocks
        ensure_kv_transfer_initialized(config, planned)
        runner.initialize_kv_cache(planned)
        scheduled = generate_scheduler_kv_cache_config([planned])
        config.cache_config.num_gpu_blocks = blocks
        init_none_hash(sha256)
        scheduler = AsyncScheduler(
            config,
            scheduled,
            StructuredOutputManager(config),
            *resolve_kv_cache_block_sizes(scheduled, config),
        )
        return Server(model, device, runner, scheduler, depth)

    yield start
    ensure_kv_transfer_shutdown()


def prompt(name: str, count: int) -> list[int]:
    """`count` tokens no prompt of another name shares."""
    return random.Random(name).choices(range(1, VOCABULARY), k=count)


pytestmark = pytest.mark.usefixtures("platform_env")


@pytest.mark.parametrize("caching", [True, False], ids=["prefix-cache", "no-prefix-cache"])
@pytest.mark.parametrize(
    ("chips", "depth"),
    [(1, 2), (1, 1), (2, 2)],
    ids=["overlapped", "collected", "two-chips"],
)
def test_selects_each_requests_next_token(
    chips: int, depth: int, caching: bool, serve: Callable[..., Server]
) -> None:
    """Without a KV connector, requests of any arrival, length and preemption each take the tokens
    that follow their own, whichever calls the steps before left in flight."""
    server = serve(
        [FULL],
        blocks=14,
        chips=chips,
        depth=depth,
        max_model_len=192,
        enable_prefix_caching=caching,
    )
    assert server.scheduler.connector is None
    shared = prompt("shared", 48)
    asked = [
        server.ask(f"r{at}", shared[: 16 * (at % 4)] + prompt(f"r{at}", 5 + 9 * at), 9 + 3 * at)
        for at in range(7)
    ]
    server.run()

    assert [list(request.output_token_ids) for request in asked] == list(
        map(server.expected, asked)
    )
    state = server.runner.ready.state
    assert not server.runner.issued and not state.selecting and state.single is None
    assert not state.batch.req_id_to_index, "no sampler reads the host batch"
    assert sum(request.num_preemptions for request in asked) > 0


def test_repeats_a_steady_step_on_the_device(serve: Callable[..., Server]) -> None:
    """While the same requests decode, each call takes the last one's output as its input and the
    host sends no token."""
    server = serve([FULL])
    asked = [server.ask(name, prompt(name, 20), 40) for name in ("a", "b", "c")]
    server.run()
    assert [list(request.output_token_ids) for request in asked] == list(
        map(server.expected, asked)
    )
    steady = [repeats for tokens, repeats in server.model.calls if len(tokens.buffer) == 3]
    assert sum(steady) >= len(steady) - 2 > 30
    assert server.device.uploads <= 2


@pytest.mark.parametrize("caching", [True, False], ids=["prefix-cache", "no-prefix-cache"])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize(
    "caches",
    [[FULL, SLIDING], [FULL, CHUNKED, SLIDING], [FULL, RECURRENT], [SLIDING, RECURRENT, FULL]],
    ids=["window", "windows", "state", "window-and-state"],
)
def test_pages_a_hybrid_cache(
    caches: list[engine.decoder.cache.Spec],
    depth: int,
    caching: bool,
    serve: Callable[..., Server],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each engine cache pages under its own window or state: a request reads what its own tokens
    wrote, from its start or past a cached prefix."""
    monkeypatch.setattr(ModelConfig, "is_hybrid", True)
    # The server fills a hybrid cache's unset options, its host tier among them.
    server = serve(caches, blocks=160, depth=depth, enable_prefix_caching=caching)
    shared = prompt("shared", 96)
    first = server.ask("first", [*shared, *prompt("first", 7)], 12)
    server.run()
    asked = [first] + [
        server.ask(f"r{at}", shared[: 32 * at] + prompt(f"r{at}", 3 + 20 * at), 20)
        for at in range(1, 5)
    ]
    server.run()

    assert [list(request.output_token_ids) for request in asked] == list(
        map(server.expected, asked)
    )
    assert (max(server.cached.get(request.request_id, 0) for request in asked) > 0) is caching


@pytest.mark.parametrize("disk", [False, True], ids=["host", "disk"])
@pytest.mark.parametrize("caches", [[FULL], [FULL, SLIDING]], ids=["history", "window"])
@pytest.mark.parametrize("chips", [1, 2])
def test_resumes_a_prefix_its_device_evicted(
    chips: int,
    caches: list[engine.decoder.cache.Spec],
    disk: bool,
    serve: Callable[..., Server],
    tmp_path: Path,
) -> None:
    """A prompt whose blocks left the device resumes from the host tier, or from the files under a
    host tier too small to keep them, with the bytes each chip wrote."""
    extra: dict[str, object] = {"cpu_bytes_to_use": 1 << 30}
    if disk:
        root = tmp_path / "tier"
        root.mkdir()
        extra = {
            "cpu_bytes_to_use": 24 * chips * PAGE * len(caches) * 2,
            "secondary_tiers": [{"type": "fs", "root_dir": str(root), "max_bytes": 1 << 30}],
        }
    server = serve(
        caches,
        blocks=40,
        chips=chips,
        max_model_len=256,
        tensor_parallel_size=chips,
        kv_transfer_config=KVTransferConfig(
            kv_connector="RNGDOffloadingConnector",
            kv_connector_module_path=offload.__name__,
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        ),
    )
    first = server.ask("first", prompt("first", 200), 4)
    server.run()
    for name in ("b", "c", "d", "e"):
        _ = server.ask(name, prompt(name, 200), 4)
        server.run()
    again = server.ask("again", prompt("first", 200), 4)
    server.run()

    assert list(again.output_token_ids) == list(first.output_token_ids) == server.expected(again)
    assert server.cached.get(again.request_id, 0) > 0
    assert again.request_id in server.loaded
    assert server.device.bulk and all(server.device.bulk)


def test_keeps_a_disk_tier_within_its_bytes(serve: Callable[..., Server], tmp_path: Path) -> None:
    """A full disk tier removes its least recent files for new ones, and requests go on, past a
    reset of the caches too."""
    root, held = tmp_path / "tier", 20 * PAGE * 2
    root.mkdir()
    tier = {"type": "fs", "root_dir": str(root), "max_bytes": held}
    server = serve(
        [FULL],
        blocks=40,
        max_model_len=256,
        kv_transfer_config=KVTransferConfig(
            kv_connector="RNGDOffloadingConnector",
            kv_connector_module_path=offload.__name__,
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 14 * PAGE * 2,
                "secondary_tiers": [tier],
            },
        ),
    )
    for name in ("a", "b", "c", "d"):
        request = server.ask(name, prompt(name, 200), 4)
        server.run()
        assert list(request.output_token_ids) == server.expected(request)

    files = [path.stat().st_size for path in root.rglob("*") if path.is_file()]
    assert 0 < sum(files) <= held
    assert server.scheduler.reset_prefix_cache(reset_connector=True)
    request = server.ask("e", prompt("d", 200), 4)
    server.run()
    assert list(request.output_token_ids) == server.expected(request)


def test_refuses_partial_records_of_wider_chunks(serve: Callable[..., Server]) -> None:
    """A partial record ends within a chunk of several blocks, which the worker cannot store."""
    with pytest.raises(ValueError, match="chunks of one block"):
        _ = serve(
            [FULL],
            blocks=40,
            max_model_len=256,
            kv_transfer_config=KVTransferConfig(
                kv_connector="RNGDOffloadingConnector",
                kv_connector_module_path=offload.__name__,
                kv_role="kv_both",
                kv_connector_extra_config={
                    "partial_store": True,
                    "blocks_per_chunk": 2,
                    "cpu_bytes_to_use": 1 << 30,
                },
            ),
        )


def test_decodes_a_prompt_another_server_computed(
    serve: Callable[..., Server], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decode server loads a handed prompt from the shared tier up to its last block hash, past
    the last whole block of its history, and continues it with the same tokens."""
    monkeypatch.setattr(ModelConfig, "is_hybrid", True)
    history = engine.decoder.cache.Spec.Paged([0, 1], 2 * BLOCK, 2 * PAGE)
    tokens = prompt("handed", 7 * BLOCK + 5)

    def start(preset: str) -> Server:
        # The prefill server leaves its files as it ends.
        tier = {"type": "fs", "root_dir": str(tmp_path), "shared": True, "owned": False}
        return serve(
            [history, SLIDING],
            blocks=40,
            max_model_len=256,
            kv_transfer_config=KVTransferConfig(
                kv_connector="RNGDOffloadingConnector",
                kv_connector_module_path=offload.__name__,
                kv_role="kv_both",
                kv_connector_extra_config={
                    "preset": preset,
                    "cpu_bytes_to_use": 1 << 30,
                    "secondary_tiers": [{**tier, "max_bytes": 1 << 30}],
                },
            ),
        )

    def ask(server: Server, count: int, role: str) -> Request:
        roles = {"kv_transfer_params": {role: {}}}
        request = server.ask("handed", tokens, count, extra_args=roles)
        server.run()
        return request

    _ = ask(start("prefill"), 1, "remote_decoder")
    ensure_kv_transfer_shutdown()
    decode = start("decode")
    request = ask(decode, 6, "remote_prefiller")

    assert request.request_id in decode.loaded
    assert decode.cached[request.request_id] == 7 * BLOCK
    assert list(request.output_token_ids) == decode.expected(request)


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("collect", "expected", "gc_enabled"),
    [
        ("young", [0, 0, 0], False),
        (2, [0, 1, 0, 1], False),
        (None, [], True),
    ],
    ids=["young", "every-two-steps", "disabled"],
)
def test_runner_collects_gc_per_section_policy(
    served: Path,
    monkeypatch: pytest.MonkeyPatch,
    collect: str | int | None,
    expected: list[int],
    gc_enabled: bool,
) -> None:
    """Runner disables cyclic GC when `Section.collect` is set and runs gen-0/gen-1 per step."""
    gc.enable()
    try:
        config = EngineArgs(
            model=str(served),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            additional_config={"furiosa": {"collect": collect}},
        ).create_engine_config()
        runner = Causal(config)
        assert gc.isenabled() is gc_enabled

        def retired(_scheduler: object) -> set[str]:
            return set()

        def nothing(*_arguments: object) -> None:
            return None

        ready = SimpleNamespace(
            loaded=SimpleNamespace(selection=None, adapters=None, decoder=None),
            state=SimpleNamespace(update=retired),
            caches=[],
            connector=NO_OP_KV_CONNECTOR,
        )
        monkeypatch.setattr(Causal, "ready", ready)
        monkeypatch.setattr(decoder_runner, "Step", nothing)
        monkeypatch.setattr(runner, "forward", nothing)
        generations: list[int] = []

        def record_collect(generation: int = 2) -> int:
            generations.append(generation)
            return 0

        monkeypatch.setattr(gc, "collect", record_collect)
        sched = SchedulerOutput.make_empty()
        sched.num_scheduled_tokens = {"r0": 1}
        for _ in range(len(expected) or 2):
            assert runner.execute_model(sched) is None
        assert generations == expected
    finally:
        gc.enable()
