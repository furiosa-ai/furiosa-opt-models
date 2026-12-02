"""SGLang's cache hooks copy the token rows it selects to and from the engine cache."""

import subprocess
import sys
from collections.abc import Sequence

import pytest


def test_offload_hooks_copy_cache_rows() -> None:
    # Isolate the device owner from the HTTP server started by the other tests.
    _ = subprocess.run([sys.executable, __file__, "copy"], check=True, timeout=180)


def test_copy_hooks_follow_the_engine_layout() -> None:
    """The rows the hooks move into other blocks serve later tokens bit for bit as where the engine
    wrote them."""
    _ = subprocess.run([sys.executable, __file__, "layout"], check=True, timeout=300)


@pytest.mark.parametrize(
    ("slots", "pages"),
    [(range(16, 32), [1]), ([*range(48, 64), *range(16, 32)], [3, 1]), ([], [])],
    ids=["one", "out-of-order", "none"],
)
def test_hierarchical_cache_moves_whole_pages(slots: Sequence[int], pages: list[int]) -> None:
    """SGLang's hierarchical cache names the pages it moves by their token slots, in its order."""
    import torch

    from furiosa_opt_sglang import offload

    assert offload.pages(torch.tensor(list(slots), dtype=torch.int64), 16) == pages


def test_hierarchical_cache_requires_positive_page_size() -> None:
    import torch

    from furiosa_opt_sglang import offload

    with pytest.raises(ValueError, match="page size must be positive"):
        _ = offload.pages(torch.empty(0, dtype=torch.int64), 0)


@pytest.mark.parametrize("coalescing", [False, True], ids=["direct", "coalesced"])
def test_layer_load_callbacks_submit_one_copy_per_layer(coalescing: bool) -> None:
    import torch

    from furiosa_opt_sglang.offload import Host

    class Copy:
        def __init__(self) -> None:
            self.wait_count = 0

        def wait(self) -> None:
            self.wait_count += 1

    class Copier:
        def __init__(self) -> None:
            self.calls = []
            self.copy = Copy()

        def copy_in(self, pages, host_cache, *, coalesce=False, layer_id=None):
            self.calls.append((pages, host_cache, coalesce, layer_id))
            return self.copy

    host = Host.__new__(Host)
    host.page_size = 2
    host.layer_num = 2
    host.coalescing = coalescing
    host.host_cache = object()
    host.copier = Copier()
    host.engine_group_indices = (0,)
    host_indices = torch.tensor([4, 5], dtype=torch.int64)
    device_indices = torch.tensor([2, 3], dtype=torch.int64)

    host.load_to_device_per_layer(None, host_indices, device_indices, 0, "cpu")
    host.load_to_device_per_layer(None, host_indices, device_indices, 1, "cpu")

    assert host.copier.calls == [
        ([(2, [(0, 1)])], host.host_cache, coalescing, 0),
        ([(2, [(0, 1)])], host.host_cache, coalescing, 1),
    ]
    assert host.copier.copy.wait_count == 2


def test_async_layer_copies_can_be_settled_individually() -> None:
    from threading import local

    import torch

    from furiosa_opt_sglang.offload import Host

    class Copy:
        def wait(self) -> None:
            pass

    class Copier:
        def __init__(self) -> None:
            self.copies = [Copy(), Copy()]

        def copy_in(self, pages, host_cache, *, coalesce=False, layer_id=None):
            return self.copies[layer_id]

    host = Host.__new__(Host)
    host.page_size = 2
    host.layer_num = 2
    host.coalescing = False
    host.host_cache = object()
    host.copier = Copier()
    host.engine_group_indices = (0,)
    host._copy_batch = local()
    host.begin_async_copy_batch()
    host_indices = torch.tensor([4, 5], dtype=torch.int64)
    device_indices = torch.tensor([2, 3], dtype=torch.int64)

    host.load_to_device_per_layer(None, host_indices, device_indices, 0, "cpu")
    host.load_to_device_per_layer(None, host_indices, device_indices, 1, "cpu")

    assert host.finish_layer_copy_batch(0) == [host.copier.copies[0]]
    assert host.finish_layer_copy_batch(1) == [host.copier.copies[1]]
    assert host.finish_async_copy_batch() == []


def test_transfer_enqueues_layers_before_waiting_and_signals_each_after_its_copy() -> None:
    _ = subprocess.run([sys.executable, __file__, "transfer-concurrency"], check=True, timeout=30)


def transfer_concurrency() -> None:
    import types
    from contextlib import nullcontext
    from pathlib import Path
    from types import SimpleNamespace

    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo / "integrations/furiosa-opt-sglang"))
    sys.path.insert(0, str(repo / "crates/furiosa-opt-engine/python"))

    def package(name: str) -> types.ModuleType:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
        return module

    package("sglang")
    package("sglang.srt")
    package("sglang.srt.mem_cache")
    l2_transfer = types.ModuleType("sglang.srt.mem_cache.l2_transfer")
    l2_transfer.L2TransferEngine = type("L2TransferEngine", (), {})
    l2_transfer.TransferCompletion = type("TransferCompletion", (), {})
    l2_transfer.device_module = SimpleNamespace(stream=lambda _stream: nullcontext())
    l2_transfer.make_timing_event_pair = lambda: None
    sys.modules[l2_transfer.__name__] = l2_transfer
    package("sglang.srt.mem_cache.pool_host")
    host_base = types.ModuleType("sglang.srt.mem_cache.pool_host.base")
    host_base.shared_host_layout_domains = lambda _pools: []
    sys.modules[host_base.__name__] = host_base

    from furiosa_opt_sglang import transfer

    events = []

    class Copy:
        def __init__(self, layer_id: int) -> None:
            self.layer_id = layer_id

        def wait(self) -> None:
            events.append(("copy", self.layer_id))

    class Host:
        def __init__(self) -> None:
            self.pending = {}

        def load_to_device_per_layer_physical(
            self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft
        ) -> None:
            events.append(("submit", layer_id))
            self.pending[layer_id] = [Copy(layer_id)]

        def finish_layer_copy_batch(self, layer_id: int) -> list[Copy]:
            return self.pending.pop(layer_id, [])

    host = Host()
    entry = SimpleNamespace(
        host_pool=host,
        layer_mapper=lambda layer_id: 1 - layer_id,
        device_pool=object(),
        host_indices=object(),
        device_indices=object(),
        is_draft=False,
    )
    operation = object.__new__(transfer._TransferOperation)
    operation.transfer_layer_id_max = 2
    operation.on_layer_done = lambda layer_id: events.append(("ready", layer_id))
    operation.engine = SimpleNamespace(io_backend="cpu")
    operation._failure = None
    operation._layer_copies = []

    operation._load_layers([entry])

    assert events == [("submit", 1), ("submit", 0)]

    operation._complete_layers()

    assert events == [
        ("submit", 1),
        ("submit", 0),
        ("copy", 1),
        ("ready", 0),
        ("copy", 0),
        ("ready", 1),
    ]

    class FailedCopy:
        def wait(self) -> None:
            events.append(("copy-error", 0))
            raise RuntimeError("DMA failed")

    events.clear()
    operation._layer_copies = [(0, [FailedCopy()]), (1, [Copy(1)])]
    operation._failure = None
    operation._complete_layers()

    assert events == [("copy-error", 0), ("copy", 1)]
    assert isinstance(operation._failure, RuntimeError)


def test_host_pages_share_pinned_allocations_up_to_256_mib(monkeypatch) -> None:
    from furiosa_opt_sglang import offload
    from furiosa_opt_sglang.offload import Host

    class HostBufferPool:
        MAX_PACKED_ALLOCATION_BYTES = 256 << 20

        def __init__(self, buffer_bytes, buffer_count, *, max_packed_allocation_bytes=None):
            self.args = (buffer_bytes, buffer_count, max_packed_allocation_bytes)

    monkeypatch.setattr(offload.engine, "HostBufferPool", HostBufferPool, raising=False)
    host = Host.__new__(Host)
    host.layout = type("Layout", (), {"buffer_bytes": 64})()
    host.page_num = 9

    assert host.init_kv_buffer() == [host.host_cache]
    assert host.host_cache.args == (64, 9, 256 << 20)


@pytest.mark.parametrize(
    ("budget_mib", "page_mib", "expected_pages", "expected_allocations"),
    [(257, 20, 12, 1), (260, 20, 13, 2), (600, 300, 2, 2)],
)
def test_sglang_host_capacity_uses_whole_pages_within_budget(
    monkeypatch,
    caplog,
    budget_mib: int,
    page_mib: int,
    expected_pages: int,
    expected_allocations: int,
) -> None:
    from furiosa_opt_sglang import offload
    from furiosa_opt_sglang.offload import Host

    class HostBufferPool:
        MAX_PACKED_ALLOCATION_BYTES = 256 << 20

        @staticmethod
        def buffer_count_for_budget(buffer_bytes: int, budget_bytes: int) -> int:
            return budget_bytes // buffer_bytes

    monkeypatch.setattr(offload.engine, "HostBufferPool", HostBufferPool, raising=False)
    monkeypatch.setattr(offload.HostKVCache, "_allocate_host_buffer", lambda self: None)
    host = Host.__new__(Host)
    host.layout = type("Layout", (), {"buffer_bytes": page_mib << 20})()
    host._host_budget_bytes = budget_mib << 20
    host.page_size = 16
    caplog.set_level("INFO", logger=offload.logger.name)

    host._allocate_host_buffer()

    assert host.page_num == expected_pages
    assert host.size == expected_pages * host.page_size
    assert f"{expected_allocations} allocations" in caplog.text


def test_sglang_coalescing_option_leaves_storage_config_unchanged() -> None:
    from furiosa_opt_sglang.offload import _take_coalescing_option

    options = {"coalescing": True, "file_storage_path": "/tmp/cache"}

    assert _take_coalescing_option(options) == (True, {"file_storage_path": "/tmp/cache"})
    assert options == {"coalescing": True, "file_storage_path": "/tmp/cache"}


def test_mooncake_storage_rejects_host_copy_coalescing() -> None:
    from furiosa_opt_sglang.offload import _take_coalescing_option

    with pytest.raises(ValueError, match="Mooncake storage does not support coalescing"):
        _take_coalescing_option({"coalescing": True}, storage_backend="mooncake")


def test_sglang_coalescing_option_must_be_boolean() -> None:
    from furiosa_opt_sglang.offload import _take_coalescing_option

    with pytest.raises(ValueError, match="coalescing must be a boolean"):
        _ = _take_coalescing_option({"coalescing": "yes"})


@pytest.mark.parametrize(
    ("slots", "reason"),
    [
        (range(16, 24), "hierarchical cache transfers move whole pages"),
        (range(8, 24), "a hierarchical cache page is a page's consecutive token slots"),
        ([*range(16, 31), 33], "a hierarchical cache page is a page's consecutive token slots"),
    ],
    ids=["partial", "unaligned", "gap"],
)
def test_hierarchical_cache_refuses_partial_pages(slots: Sequence[int], reason: str) -> None:
    """Token slots that are not whole pages of consecutive slots name no pages."""
    import torch

    from furiosa_opt_sglang import offload

    with pytest.raises(ValueError, match=reason):
        _ = offload.pages(torch.tensor(list(slots), dtype=torch.int64), 16)


@pytest.mark.parametrize(
    ("shape", "floating"), [((16,), True), ((2, 8), False)], ids=["float", "two-dimensional"]
)
def test_hierarchical_cache_refuses_other_slot_tensors(
    shape: tuple[int, ...], floating: bool
) -> None:
    """Token slots in a tensor other than one row of integers name no pages, though their values
    fill a whole page."""
    import torch

    from furiosa_opt_sglang import offload

    dtype = torch.float32 if floating else torch.int64
    with pytest.raises(ValueError, match="by a 1-D integer tensor"):
        _ = offload.pages(torch.arange(16, 32, dtype=dtype).reshape(shape), 16)


def test_file_storage_round_trips_engine_host_page(tmp_path) -> None:
    import torch
    from sglang.srt.mem_cache.hicache_storage import (
        HiCacheStorageConfig,
        PoolName,
        PoolTransfer,
    )

    from furiosa_opt_sglang.offload import Host
    from furiosa_opt_sglang.storage import FuriosaHiCacheFile

    class HostBufferPool:
        buffer_bytes = 12

        def __init__(self) -> None:
            self.pages = [bytearray(self.buffer_bytes) for _ in range(2)]

        def buffer(self, index: int) -> object:
            class Buffer:
                def __init__(self, page: bytearray) -> None:
                    self.page = page

                def access(self) -> memoryview:
                    return memoryview(self.page)

            return Buffer(self.pages[index])

    host = Host.__new__(Host)
    host.page_size = 4
    host.page_num = 2
    host.dtype = torch.uint8
    host_cache = HostBufferPool()
    host.host_cache = host_cache
    expected = bytes(range(1, 13))
    host_cache.pages[1][:] = expected

    assert host.get_dummy_flat_data_page().numel() == 12
    page = host.get_data_page(4)
    assert page.tolist() == list(expected)
    config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="engine-cache-test",
        extra_config={"file_storage_path": str(tmp_path)},
    )
    storage = FuriosaHiCacheFile(config)
    storage.register_mem_host_pool_v2(host, PoolName.KV)
    transfer = PoolTransfer(
        name=PoolName.KV,
        host_indices=torch.tensor([4, 5, 6, 7]),
        keys=["page-key"],
    )
    try:
        assert storage.batch_set_v2([transfer]) == {PoolName.KV: [True]}
        host_cache.pages[1][:] = bytes(12)
        assert storage.batch_get_v2([transfer]) == {PoolName.KV: [True]}
        assert bytes(host_cache.pages[1]) == expected
    finally:
        storage.close()


def test_mamba_pool_copies_and_restores_slots() -> None:
    from array import array
    from collections.abc import Callable
    from typing import cast

    import torch
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.memory_pool import (
        HybridReqToTokenPool,
        NoOpMHATokenToKVPool,
    )
    from sglang.srt.sampling.sampling_params import SamplingParams

    from furiosa_opt_sglang.recurrent import Config

    config = Config(hidden_size=8, num_hidden_layers=2)
    pool = HybridReqToTokenPool(
        size=2,
        mamba_size=3,
        mamba_spec_state_size=2,
        max_context_len=32,
        device="cpu",
        enable_memory_saver=False,
        cache_params=config.mamba2_cache_params,
        mamba_layer_ids=[0, 1],
        enable_mamba_extra_buffer=False,
        enable_overlap_schedule=False,
    )
    requests = [Req(str(i), "", array("i", [1, 2]), SamplingParams()) for i in range(2)]
    rows = pool.alloc(requests)
    assert rows is not None
    slots = pool.get_mamba_indices(torch.tensor(rows))
    # PyTorch erases element types from integer tensor list conversion.
    integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)
    for req, slot in zip(requests, integers(slots), strict=True):
        assert req.kv.mamba_pool_idx is not None
        assert slot == int(req.kv.mamba_pool_idx)
    cache = pool.mamba_pool.mamba_cache
    assert cache.conv[0].shape == (2, 4, 16, 4)
    assert cache.temporal.shape == (2, 4, 16, 16)
    for layer in range(2):
        cache.conv[0][layer, slots[0]] = layer + 1
        cache.temporal[layer, slots[0]] = layer + 3
    # SGLang leaves its state snapshot API unannotated.
    save = cast(
        "Callable[[torch.Tensor], tuple[list[torch.Tensor], torch.Tensor]]",
        pool.mamba_pool.get_cpu_copy,
    )
    restore = cast(
        "Callable[[tuple[list[torch.Tensor], torch.Tensor], torch.Tensor], None]",
        pool.mamba_pool.load_cpu_copy,
    )
    snapshot = save(slots[:1])
    pool.mamba_pool.copy_from(slots[:1], slots[1:])
    pool.mamba_pool.clear_slots(slots[:1])
    assert not cache.conv[0][:, slots[0]].any()
    assert not cache.temporal[:, slots[0]].any()
    for layer in range(2):
        assert torch.all(cache.conv[0][layer, slots[1]] == layer + 1)
        assert torch.all(cache.temporal[layer, slots[1]] == layer + 3)
    restore(snapshot, slots[:1])
    torch.testing.assert_close(cache.conv[0][:, slots[0]], cache.conv[0][:, slots[1]])
    torch.testing.assert_close(cache.temporal[:, slots[0]], cache.temporal[:, slots[1]])
    for req in requests:
        pool.free_mamba_cache(req)
        pool.free(req)
    assert pool.available_size() == 2
    assert pool.mamba_allocator.available_size() == 3
    pool.clear()
    assert not pool.req_index_to_mamba_index_mapping.any()
    tokens = NoOpMHATokenToKVPool(32, 1, torch.bfloat16, 1, 8, 0, "cpu", enable_memory_saver=False)
    # SGLang leaves its token-pool snapshot API unannotated.
    copy = cast("Callable[..., list[torch.Tensor]]", tokens.get_cpu_copy)
    load = cast("Callable[..., None]", tokens.load_cpu_copy)
    assert copy(torch.tensor([1, 31]), mamba_indices=slots) == []
    load([], torch.tensor([1, 31]), mamba_indices=slots)
    assert tokens.get_kv_size_bytes() == (0, 0)


def copy_blocks() -> None:
    from collections.abc import Callable
    from typing import cast

    import huggingface_hub
    import torch
    from transformers import AutoConfig

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.cache import Cache, Pages
    from furiosa_opt_sglang.decoder import PES, Decoder, Location

    # Hub overloads include untyped progress and user-agent parameters.
    download = cast("Callable[[str], str]", huggingface_hub.snapshot_download)
    directory = download("Qwen/Qwen3-1.7B")
    config = AutoConfig.from_pretrained(directory)
    device = engine.Device(engine.Placement.visible([0], PES))
    decoder = Decoder.load(
        Location(directory, None), engine.LoadOptions(), device, config.vocab_size
    )
    assert decoder.model is not None
    heads, head = config.num_key_value_heads, config.head_dim
    block, layers = decoder.pool.block, len(decoder.layers)
    cache = Cache(decoder.model.cache, Pages.parse(decoder, heads, head), 4 * block)
    source = torch.tensor([block + 1, block + 3])
    target = torch.tensor([2 * block + 2, 2 * block + 5])
    expected = [
        [[torch.full((2, heads, head), layer + kind + 1, dtype=torch.bfloat16) for kind in (0, 1)]]
        for layer in range(layers)
    ]
    cache.load_cpu_copy(expected, source)
    cache.move_kv_cache(target, source)
    for layer, chunks in enumerate(cache.get_cpu_copy(target)):
        for got, want in zip(chunks[0], expected[layer][0], strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert cache.get_cpu_copy(torch.empty(0, dtype=torch.long))[0][0][0].numel() == 0


def follow_layout() -> None:
    from collections.abc import Callable
    from typing import cast

    import huggingface_hub
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoTokenizer

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.cache import Cache, Pages
    from furiosa_opt_sglang.decoder import PES, Decoder, Location

    # Hub overloads include untyped progress and user-agent parameters.
    download = cast("Callable[[str], str]", huggingface_hub.snapshot_download)
    directory = download("Qwen/Qwen3-0.6B")
    config = AutoConfig.from_pretrained(directory)
    tokenizer = AutoTokenizer.from_pretrained(directory)
    device = engine.Device(engine.Placement.visible([0], PES))
    # The base model's hidden rows tell apart attention over any other cache rows.
    options = engine.LoadOptions().architecture("Qwen3Model")
    decoder = Decoder.load(Location(directory, None), options, device, config.vocab_size)
    block, model = decoder.pool.block, decoder.model
    assert model is not None
    pages = Pages.parse(decoder, config.num_key_value_heads, config.head_dim)
    cache = Cache(model.cache, pages, 9 * block)
    storage = cache.storage
    assert storage is not None
    text = "The capital of France is Paris. The capital of Japan is Tokyo. The capital of Italy is"
    prompt = tokenizer(text).input_ids
    other = tokenizer("Water boils at one hundred degrees. " * 4).input_ids
    # The prompt ends inside a block, so a wrong row order moves bytes of other rows.
    assert block < len(prompt) < len(other) and len(prompt) % block
    source, target = [1, 2, 3, 4], [5, 6, 7, 8]

    def call(
        blocks: list[int], cached: int, ids: list[int], keep: engine.decoder.Keep
    ) -> torch.Tensor:
        tokens = engine.HostTensor.from_dlpack(np.asarray(ids, dtype=np.int32)).to_hbm(device)
        request = engine.decoder.Request([blocks], cached, tokens, keep)
        return torch.as_tensor(model.forward([request], storage).to_host().numpy())

    def prefill(blocks: list[int], ids: list[int]) -> None:
        for start in range(0, len(ids), decoder.rows):
            _ = call(blocks, start, ids[start : start + decoder.rows], engine.decoder.Keep.NONE)

    def extend(blocks: list[int]) -> torch.Tensor:
        """The hidden rows of eight more tokens after the prompt, a call each."""
        positions = enumerate(other[:8], start=len(prompt))
        return torch.cat([call(blocks, p, [t], engine.decoder.Keep.LAST) for p, t in positions])

    def slots(blocks: list[int]) -> torch.Tensor:
        return torch.tensor([blocks[p // block] * block + p % block for p in range(len(prompt))])

    # Rows another sequence left in the target blocks stand in for whatever a transfer misses.
    prefill(target, other)
    prefill(source, prompt)
    cache.move_kv_cache(slots(target), slots(source))
    assert torch.equal(extend(target), extend(source))


if __name__ == "__main__":
    {
        "copy": copy_blocks,
        "layout": follow_layout,
        "transfer-concurrency": transfer_concurrency,
    }[sys.argv[1]]()
