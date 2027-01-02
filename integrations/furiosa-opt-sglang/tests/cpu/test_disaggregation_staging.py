from __future__ import annotations

import struct
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_page_leases_cannot_be_reused_until_local_copy_finishes() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool, TransferKind

    leases = PageLeasePool(2)
    lease = leases.reserve([1])
    assert leases.try_acquire(2) is None
    leases.begin(lease, TransferKind.COPY)
    with pytest.raises(RuntimeError, match="active"):
        leases.release(lease)
    leases.finish(lease, TransferKind.COPY)
    leases.release(lease)
    assert leases.idle()


def test_page_lease_admission_pauses_atomically_and_resumes() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool

    leases = PageLeasePool(3)
    first = leases.try_acquire(2)
    assert first is not None and first.pages == (0, 1)
    active = leases.reserve((2,))
    assert not leases.pause_if_idle()
    leases.release(active)
    remaining = leases.try_acquire(1)
    assert remaining is not None and remaining.pages == (2,)
    leases.release(remaining)
    leases.release(first)
    assert leases.pause_if_idle()
    with pytest.raises(RuntimeError, match="admission is closed"):
        leases.try_acquire(1)
    with pytest.raises(RuntimeError, match="admission is closed"):
        leases.reserve((0,))
    leases.resume()
    resumed = leases.try_acquire(3)
    assert resumed is not None and resumed.pages == (0, 1, 2)


def test_manager_staging_release_is_atomic_when_a_ring_is_active() -> None:
    from furiosa_opt_sglang.disaggregation.staging import release_manager_staging

    buffers = [SimpleNamespace(idle=Mock(return_value=True), detach_cache=Mock()) for _ in range(2)]
    buffers[1].idle.return_value = False
    buffers[0].pause_if_idle = Mock(return_value=True)
    buffers[1].pause_if_idle = Mock(return_value=False)
    for buffer in buffers:
        buffer.resume = Mock()
    group = SimpleNamespace(close=Mock())
    manager = SimpleNamespace(
        _staging_group=group,
        _staging_ctx=SimpleNamespace(buffers=buffers, allocator=None),
    )

    with pytest.raises(RuntimeError, match="active page leases"):
        release_manager_staging(manager)

    for buffer in buffers:
        buffer.detach_cache.assert_not_called()
    buffers[0].resume.assert_called_once_with()
    buffers[1].resume.assert_not_called()
    group.close.assert_not_called()
    assert manager._staging_group is group


def test_manager_staging_release_closes_native_copy_bridge() -> None:
    from furiosa_opt_sglang.disaggregation.staging import release_manager_staging

    buffers = [SimpleNamespace(idle=Mock(return_value=True), detach_cache=Mock()) for _ in range(2)]
    for buffer in buffers:
        buffer.pause_if_idle = Mock(return_value=True)
        buffer.resume = Mock()
    group = SimpleNamespace(close=Mock())
    manager = SimpleNamespace(
        _staging_group=group,
        _staging_ctx=SimpleNamespace(buffers=buffers, allocator=None),
    )

    release_manager_staging(manager)

    for buffer in buffers:
        buffer.detach_cache.assert_called_once_with()
    group.close.assert_called_once_with()
    assert manager._staging_group is None


def test_manager_staging_attach_rolls_back_partial_existing_group() -> None:
    from furiosa_opt_sglang.disaggregation.staging import attach_manager_staging

    cache = SimpleNamespace(storages=(object(),), accelerator=object())
    group = SimpleNamespace(caches=cache.storages, close=Mock())

    class Buffer:
        def __init__(self, *, fail: bool = False) -> None:
            self._group = None
            self.fail = fail
            self.detached = 0
            self.resumed = 0

        def attach_cache(self, _cache, attached_group) -> None:
            self._group = attached_group
            if self.fail:
                raise RuntimeError("registration failed")

        def detach_cache(self) -> None:
            self._group = None
            self.detached += 1

        def resume(self) -> None:
            self.resumed += 1

    buffers = [Buffer(), Buffer(fail=True)]
    manager = SimpleNamespace(
        _staging_group=group,
        _staging_ctx=SimpleNamespace(buffers=buffers, allocator=None),
    )

    with pytest.raises(RuntimeError, match="registration failed"):
        attach_manager_staging(manager, cache)

    assert [buffer.detached for buffer in buffers] == [1, 1]
    assert [buffer.resumed for buffer in buffers] == [0, 0]
    group.close.assert_not_called()
    assert manager._staging_group is group


def test_manager_staging_closes_lease_admission_before_detaching() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool
    from furiosa_opt_sglang.disaggregation.staging import release_manager_staging

    leases = PageLeasePool(1)
    buffer = SimpleNamespace(
        lease_pool=leases,
        idle=leases.idle,
        pause_if_idle=leases.pause_if_idle,
        resume=leases.resume,
        detach_cache=Mock(),
    )
    group = SimpleNamespace(close=Mock())
    manager = SimpleNamespace(
        _staging_group=group,
        _staging_ctx=SimpleNamespace(buffers=[buffer], allocator=None),
    )

    release_manager_staging(manager)

    with pytest.raises(RuntimeError, match="admission is closed"):
        leases.try_acquire(1)
    buffer.detach_cache.assert_called_once_with()
    group.close.assert_called_once_with()


def test_staging_buffer_reuses_binding_within_one_cache_generation() -> None:
    from furiosa_opt_sglang.disaggregation.staging import StagingBuffer

    host = SimpleNamespace(regions=lambda: ((0x1000, 8), (0x1008, 8)))
    staging = SimpleNamespace(
        capacity_pages=2,
        page_bytes=8,
        host=host,
        regions=host.regions,
        region=lambda: (0x1000, 16),
    )
    group = SimpleNamespace(
        layout=SimpleNamespace(buffer_bytes=8),
        attach=Mock(return_value=staging),
    )
    registered: list[tuple[int, int]] = []
    buffer = StagingBuffer(16, lambda address, size: registered.append((address, size)))

    first = buffer.attach_cache(object(), group)
    second = buffer.attach_cache(object(), group)

    assert first is second is staging
    group.attach.assert_called_once()
    assert registered == [(0x1000, 16)]


def test_nixl_uncertain_submission_retains_lease_until_handle_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.disaggregation.nixl as nixl
    from furiosa_opt_models.serving.staging import PageLeasePool, TransferKind

    leases = PageLeasePool(1)
    reservation = leases.try_acquire(1)
    assert reservation is not None
    leases.begin(reservation, TransferKind.TRANSPORT)
    handle = object()
    manager = object.__new__(nixl.FuriosaNixlKVManager)
    manager._staging_handles = {
        id(handle): nixl._StagingHandle(SimpleNamespace(lease_pool=leases), reservation)
    }
    manager._uncertain_staging_handles = {id(handle): handle}
    manager._staging_handle_lock = threading.Lock()
    observed: list[list[object]] = []

    def settled(self, handles, *, failure_seen):
        observed.append(handles)
        assert failure_seen
        return True, True

    monkeypatch.setattr(nixl.NixlKVManager, "_await_handles", settled)

    assert manager._await_handles([], failure_seen=True) == (True, True)

    assert observed == [[handle]]
    assert leases.idle()
    assert manager._staging_handles == {}
    assert manager._uncertain_staging_handles == {}


def test_cache_storage_lifecycle_releases_and_rebinds_transfer_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.decoder.cache as cache_module

    class Storage:
        def __init__(self, spec, _device, count):
            self.spec = spec
            self.count = count
            self.layers = (object(),)

    monkeypatch.setattr(cache_module.engine.decoder, "Cache", Storage)
    spec = SimpleNamespace(layers=(0,))
    cache = object.__new__(cache_module.Cache)
    cache.pages = SimpleNamespace(specs=(spec,), spec=spec)
    cache.page_size = 4
    cache.size = 8
    cache.accelerator = object()
    old_storage = Storage(spec, cache.accelerator, 3)
    cache._storages = [old_storage]
    cache._layer_indices = {0: 0}
    cache._layers = ()
    observed: list[tuple[str, tuple[Storage, ...]]] = []
    manager = SimpleNamespace(
        release_cache=lambda pool: observed.append(("release", pool.storages)),
        attach_cache=lambda pool: observed.append(("attach", pool.storages)),
    )
    cache._transfer_manager = manager

    cache.storage = None
    assert observed == [("release", (old_storage,))]
    assert not cache.storages

    cache.allocate()
    assert observed[-1][0] == "attach"
    assert len(observed[-1][1]) == 1
    assert observed[-1][1][0] is not old_storage


def test_cache_refuses_to_drop_storage_when_transfer_release_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.decoder.cache as cache_module

    cache = object.__new__(cache_module.Cache)
    old_storage = object()
    cache._storages = [old_storage]
    cache._layer_indices = {}
    cache._layers = ()
    cache._transfer_manager = SimpleNamespace(
        release_cache=Mock(side_effect=RuntimeError("active transfer"))
    )

    with pytest.raises(RuntimeError, match="active transfer"):
        cache.storage = None

    assert cache.storages == (old_storage,)


def test_mooncake_uses_pointerless_k_then_v_cache_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.disaggregation.mooncake as mooncake

    class Storage:
        spec = SimpleNamespace(layers=(0,))

    cache = SimpleNamespace(
        storages=(Storage(),),
        pages=SimpleNamespace(heads=2),
        page_size=4,
        bind_transfer_manager=Mock(),
        transfer_item_lens=Mock(return_value=[4, 4]),
    )
    manager = object.__new__(mooncake.FuriosaMooncakeKVManager)
    manager.engine_cache = None
    manager._remote_tp_sizes = {}
    manager._remote_tp_sizes_lock = threading.Lock()
    manager.is_mla_backend = False
    manager.is_hybrid_mla_backend = False
    manager.kv_args = SimpleNamespace(
        kv_data_ptrs=[],
        kv_data_lens=[],
        kv_item_lens=[4, 4],
        page_size=4,
    )
    attach = Mock()
    monkeypatch.setattr(mooncake, "attach_manager_staging", attach)
    monkeypatch.setattr(mooncake, "release_manager_staging", Mock())

    manager.attach_cache(cache)
    assert manager.kv_args.kv_data_ptrs == []
    assert manager.kv_args.kv_data_lens == []
    assert manager.kv_args.kv_item_lens == [4, 4]
    manager.release_cache(cache)
    assert manager.kv_args.kv_item_lens == [4, 4]
    assert attach.call_count == 1


def test_sglang_transfer_metadata_exposes_only_k_then_v_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.decoder.cache as cache_module

    cache = object.__new__(cache_module.Cache)
    cache.pages = SimpleNamespace(chips=1)
    cache._storages = [
        SimpleNamespace(spec=SimpleNamespace(layers=(1,))),
        SimpleNamespace(spec=SimpleNamespace(layers=(0,))),
    ]
    layout = SimpleNamespace(layer_ranges=(((0, 12),), ((0, 8),)))
    monkeypatch.setattr(cache_module.PageLayout, "of", Mock(return_value=layout))

    assert cache.transfer_item_lens() == [4, 6, 4, 6]

    cache._storages = [
        SimpleNamespace(spec=SimpleNamespace(layers=(0,))),
        SimpleNamespace(spec=SimpleNamespace(layers=(0,))),
    ]
    layout.layer_ranges = (((0, 8),), ((0, 8),))
    with pytest.raises(ValueError, match="layers must be unique and contiguous"):
        cache.transfer_item_lens()


def test_nixl_rejects_direct_kv_pointers() -> None:
    import furiosa_opt_sglang.disaggregation.nixl as nixl

    manager = object.__new__(nixl.FuriosaNixlKVManager)
    with pytest.raises(RuntimeError, match="bounded host staging"):
        manager.send_kvcache("peer", np.asarray([0]), [], np.asarray([0]), 0, "done")
    with pytest.raises(RuntimeError, match="bounded host staging"):
        manager.send_kvcache_slice("peer", np.asarray([0]), np.asarray([0]), "done")
    with pytest.raises(RuntimeError, match="direct DCP transfer"):
        manager.send_kvcache_dcp()
    with pytest.raises(RuntimeError, match="bounded host staging"):
        manager.send_kvcache_mixed()


def test_mooncake_rejects_direct_kv_pointers() -> None:
    import furiosa_opt_sglang.disaggregation.mooncake as mooncake

    manager = object.__new__(mooncake.FuriosaMooncakeKVManager)
    with pytest.raises(RuntimeError, match="bounded host staging"):
        manager.send_kvcache("session", np.asarray([0]), [], np.asarray([0]), None)
    with pytest.raises(RuntimeError, match="bounded host staging"):
        manager.send_kvcache_slice("session", np.asarray([0]), [], np.asarray([0]), 0, 1, 4, None)
    with pytest.raises(RuntimeError, match="direct DCP transfer"):
        manager.send_kvcache_dcp()


def test_pointerless_staging_kv_pointers_are_truthy_but_have_no_addresses() -> None:
    from furiosa_opt_sglang.disaggregation.staging import PointerlessStagingKVDataPointers

    pointers = PointerlessStagingKVDataPointers()

    assert pointers
    assert len(pointers) == 0
    assert list(pointers) == []
    assert pointers == []
    assert b"".join(struct.pack("Q", ptr) for ptr in pointers) == b""


def test_mooncake_transfer_worker_selects_staging_with_pointerless_cache() -> None:
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    import furiosa_opt_sglang.disaggregation.mooncake as mooncake
    from furiosa_opt_sglang.disaggregation.staging import (
        STAGING_BRANCH_TP_SENTINEL,
        PointerlessStagingKVDataPointers,
    )

    manager = object.__new__(mooncake.FuriosaMooncakeKVManager)
    manager.enable_trace = False
    manager.enable_staging = True
    manager.enable_deferred_decode_kv_release = False
    manager._staging_outstanding = defaultdict(int)
    manager._staging_ctx = SimpleNamespace(prefetch_requested=set(), prefetched_rooms=set())
    manager.request_status = {"room": object()}
    manager.check_status = lambda _room: manager.request_status["room"]
    manager.transfer_infos = {"room": {"session": None}}
    manager.session_lock = threading.Lock()
    manager.state_layout_rejections = {}
    manager.failed_sessions = set()
    manager._prefill_unique_rank = Mock(return_value=0)
    manager._get_dsa_cache_transfer_skip_flags = Mock(return_value=(False, False))
    manager._try_create_staging_strategy = Mock(return_value=object())
    manager._do_staging_transfer = Mock(return_value=(0, False))
    manager.send_kvcache = Mock(side_effect=AssertionError("direct KV path selected"))
    manager.send_aux = Mock(return_value=0)
    manager.conclude_transfer = Mock()
    manager.is_mla_backend = False
    manager.is_hybrid_mla_backend = False
    manager.attn_tp_size = 1
    manager.kv_args = SimpleNamespace(kv_data_ptrs=PointerlessStagingKVDataPointers())

    request = SimpleNamespace(
        is_dummy=False,
        mooncake_session_id="session",
        dst_kv_indices=np.asarray([1], dtype=np.int32),
        dst_device_kv_indices=None,
        decode_prefix_len=None,
        required_dst_info_num=1,
        endpoint="127.0.0.1",
        dst_port=1234,
        room="room",
    )
    manager.transfer_infos["room"]["session"] = request
    peer = SimpleNamespace(
        requires_dcp_relayout=False,
        dst_attn_tp_size=STAGING_BRANCH_TP_SENTINEL,
        dst_kv_ptrs=[],
        dst_kv_item_len=4,
        dst_kv_layer_ids=[],
        dst_aux_ptrs=[],
        dst_tp_rank=0,
        staging_base_ptr=0x2000,
        staging_total_size=4096,
    )
    manager.decode_kv_args_table = {"session": peer}
    chunk = SimpleNamespace(
        room="room",
        staging_counted=False,
        wait_event=None,
        prefill_kv_indices=np.asarray([0], dtype=np.int32),
        index_slice=slice(0, 1),
        is_last_chunk=True,
        state_indices=(),
        prefill_aux_index=0,
    )
    queue = SimpleNamespace(get=Mock(side_effect=(chunk, None)))

    with ThreadPoolExecutor(max_workers=1) as executor:
        manager.transfer_worker(queue, executor, staging_buffer=object())

    manager._do_staging_transfer.assert_called_once()
    manager.send_aux.assert_called_once()
    manager.send_kvcache.assert_not_called()
    assert manager.kv_args.kv_data_ptrs
    assert len(manager.kv_args.kv_data_ptrs) == 0
    assert list(manager.kv_args.kv_data_ptrs) == []


def test_nixl_transfer_worker_selects_staging_with_pointerless_cache() -> None:
    from collections import defaultdict

    from sglang.srt.disaggregation.base import KVPoll

    import furiosa_opt_sglang.disaggregation.nixl as nixl
    from furiosa_opt_sglang.disaggregation.staging import (
        STAGING_BRANCH_TP_SENTINEL,
        PointerlessStagingKVDataPointers,
    )

    class StopWorker(BaseException):
        pass

    class Queue:
        def __init__(self, chunk: SimpleNamespace) -> None:
            self.chunk = chunk

        def get(self) -> SimpleNamespace:
            if self.chunk is None:
                raise StopWorker
            chunk, self.chunk = self.chunk, None
            return chunk

    manager = object.__new__(nixl.FuriosaNixlKVManager)
    manager.enable_staging = True
    manager.enable_deferred_decode_kv_release = False
    manager._dcp_pack_buffers = []
    manager._staging_outstanding = defaultdict(int)
    manager._staging_ctx = SimpleNamespace(prefetched_rooms=set(), prefetch_requested=set())
    manager.request_status = {"room": object()}
    manager.check_status = Mock(return_value=KVPoll.Transferring)
    manager.update_status = Mock()
    manager.transfer_infos = {}
    manager.req_to_decode_prefix_len = {}
    manager.decode_kv_args_table = {}
    manager.transfer_source_rank = 0
    manager.attn_tp_size = 1
    manager.is_mla_backend = False
    manager.is_hybrid_mla_backend = False
    manager.kv_args = SimpleNamespace(kv_data_ptrs=PointerlessStagingKVDataPointers())
    manager._try_create_staging_strategy = Mock(return_value=object())
    manager._do_staging_transfer = Mock(return_value=("staged-kv", False))
    manager._await_handles = Mock(return_value=(True, False))
    manager.send_aux = Mock(return_value="aux")
    manager.send_kvcache = Mock(side_effect=AssertionError("direct KV path selected"))
    manager.send_kvcache_slice = Mock(side_effect=AssertionError("direct KV path selected"))
    manager.send_kvcache_mixed = Mock(side_effect=AssertionError("direct KV path selected"))

    request = SimpleNamespace(
        is_dummy=False,
        room="room",
        agent_name="decode-peer",
        dst_kv_indices=np.asarray([2], dtype=np.int32),
        dst_state_indices=None,
        dst_aux_index=0,
    )
    peer = SimpleNamespace(
        decode_tp_size=STAGING_BRANCH_TP_SENTINEL,
        requires_dcp_relayout=False,
        staging_base_ptr=0x2000,
        staging_total_size=4096,
        dst_aux_ptrs=[],
    )
    manager.transfer_infos["room"] = {"decode-peer": request}
    manager.decode_kv_args_table["decode-peer"] = peer
    chunk = SimpleNamespace(
        room="room",
        staging_counted=False,
        prefill_kv_indices=np.asarray([1], dtype=np.int32),
        index_slice=slice(0, 1),
        is_last_chunk=True,
        state_indices=(),
        prefill_aux_index=0,
        chunk_id=0,
    )

    with pytest.raises(StopWorker):
        manager.transfer_worker(Queue(chunk), staging_buffer=object())

    manager._do_staging_transfer.assert_called_once()
    manager.send_aux.assert_called_once()
    manager.send_kvcache.assert_not_called()
    manager.send_kvcache_slice.assert_not_called()
    manager.send_kvcache_mixed.assert_not_called()
    assert manager.kv_args.kv_data_ptrs
    assert len(manager.kv_args.kv_data_ptrs) == 0
    assert list(manager.kv_args.kv_data_ptrs) == []


def test_transfer_managers_refuse_kv_pointer_registration() -> None:
    import furiosa_opt_sglang.disaggregation.mooncake as mooncake
    import furiosa_opt_sglang.disaggregation.nixl as nixl

    nixl_manager = object.__new__(nixl.FuriosaNixlKVManager)
    nixl_manager.kv_args = SimpleNamespace(
        kv_data_ptrs=[0x1000], kv_data_lens=[4], kv_data_mem_kinds=["VRAM"]
    )
    with pytest.raises(RuntimeError, match="must not expose device pointers"):
        nixl_manager.register_buffer_to_engine()

    mooncake_manager = object.__new__(mooncake.FuriosaMooncakeKVManager)
    mooncake_manager.kv_args = SimpleNamespace(kv_data_ptrs=[0x1000], kv_data_lens=[4])
    with pytest.raises(RuntimeError, match="must not expose device pointers"):
        mooncake_manager.register_buffer_to_engine()


def test_transfer_manager_refuses_separate_sglang_draft_pool() -> None:
    from furiosa_opt_sglang.hooks import attach_transfer_manager

    owner = SimpleNamespace(draft_token_to_kv_pool=object())
    with pytest.raises(NotImplementedError, match="separate draft KV pool"):
        attach_transfer_manager(Mock(), owner)


def test_nixl_attaches_pointerless_k_then_v_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    import furiosa_opt_sglang.disaggregation.nixl as nixl

    storage = SimpleNamespace(count=3)
    cache = SimpleNamespace(
        storages=(storage,),
        pages=SimpleNamespace(heads=2),
        page_size=4,
        bind_transfer_manager=Mock(),
        transfer_item_lens=Mock(return_value=[4, 6, 4, 6]),
    )
    manager = object.__new__(nixl.FuriosaNixlKVManager)
    manager.engine_cache = None
    manager.kv_args = SimpleNamespace(
        kv_data_ptrs=[],
        kv_data_lens=[],
        kv_data_mem_kinds=[],
        kv_item_lens=[4, 6, 4, 6],
        page_size=4,
    )
    monkeypatch.setattr(nixl, "attach_manager_staging", Mock())

    manager.attach_cache(cache)

    assert manager.kv_args.kv_data_ptrs
    assert len(manager.kv_args.kv_data_ptrs) == 0
    assert list(manager.kv_args.kv_data_ptrs) == []
    assert manager.engine_cache is cache
    assert manager.kv_buffer_tensors == {
        "k_buffers": [None, None],
        "v_buffers": [None, None],
        "page_size": 4,
    }
    cache.bind_transfer_manager.assert_called_once_with(manager)

    manager.kv_args.kv_data_ptrs = [0x1000]
    manager.engine_cache = None
    with pytest.raises(ValueError, match="must not expose device KV pointers"):
        manager.attach_cache(cache)

    import furiosa_opt_sglang.disaggregation.staging as staging

    monkeypatch.setattr(staging, "release_manager_staging", Mock())
    manager.engine_cache = cache
    manager.release_cache(cache)
    assert manager.kv_args.kv_data_ptrs == []
    assert not manager.kv_args.kv_data_ptrs


def test_mooncake_attaches_pointerless_staging_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    import furiosa_opt_sglang.disaggregation.mooncake as mooncake

    class Storage:
        spec = SimpleNamespace(layers=(0,))

    cache = SimpleNamespace(
        storages=(Storage(),),
        pages=SimpleNamespace(heads=2),
        page_size=4,
        bind_transfer_manager=Mock(),
        transfer_item_lens=Mock(return_value=[4, 4]),
    )
    manager = object.__new__(mooncake.FuriosaMooncakeKVManager)
    manager.engine_cache = None
    manager._remote_tp_sizes = {}
    manager._remote_tp_sizes_lock = threading.Lock()
    manager.is_mla_backend = False
    manager.is_hybrid_mla_backend = False
    manager.kv_args = SimpleNamespace(
        kv_data_ptrs=[],
        kv_data_lens=[],
        kv_item_lens=[4, 4],
        page_size=4,
    )
    monkeypatch.setattr(mooncake, "attach_manager_staging", Mock())

    manager.attach_cache(cache)

    assert manager.kv_args.kv_data_ptrs
    assert len(manager.kv_args.kv_data_ptrs) == 0
    assert list(manager.kv_args.kv_data_ptrs) == []

    monkeypatch.setattr(mooncake, "release_manager_staging", Mock())
    manager.engine_cache = cache
    manager.release_cache(cache)
    assert manager.kv_args.kv_data_ptrs == []
    assert not manager.kv_args.kv_data_ptrs


def test_nixl_staging_registration_keeps_geometry_without_device_pointers() -> None:
    import furiosa_opt_sglang.disaggregation.nixl as nixl

    message = [
        b"None",
        b"127.0.0.1",
        b"1234",
        b"peer",
        b"agent-metadata",
        b"",
        b"",
        b"",
        b"0",
        b"1",
        b"0",
        b"4",
        b"",
        b"",
        struct.pack("Q", 0x1000),
        b"4096",
        b"0",
        b"",
        struct.pack("QQ", 4, 8),
        b"",
        b"",
        b"1",
        b"0",
    ]

    info = nixl._parse_staged_kv_args_register_info(nixl._KVArgsRegisterInfo, message)

    assert info.dst_kv_ptrs == []
    assert info.dst_kv_item_lens == [4, 8]
    assert info.staging_base_ptr == 0x1000
    assert info.staging_total_size == 4096

    message[14] = b""
    message[15] = b""
    with pytest.raises(ValueError, match="dst_kv_item_lens length mismatch"):
        nixl._parse_staged_kv_args_register_info(nixl._KVArgsRegisterInfo, message)

    message[14] = struct.pack("Q", 0x1000)
    message[15] = b"4096"
    message[5] = struct.pack("Q", 0x2000)
    with pytest.raises(ValueError, match="dst_kv_item_lens length mismatch"):
        nixl._parse_staged_kv_args_register_info(nixl._KVArgsRegisterInfo, message)


def test_engine_cache_exposes_item_geometry_without_device_pointers() -> None:
    from furiosa_opt_sglang.decoder.cache import Cache

    cache = object.__new__(Cache)
    cache.transfer_item_lens = Mock(return_value=[4, 4])

    assert cache.get_contiguous_buf_infos() == ([], [], [4, 4])


def test_shared_staging_routes_page_copies_through_the_native_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_models.serving.staging as staging_module
    from furiosa_opt_models.serving.staging import LayerPageRoutes, PageStaging

    class HostPool:
        buffer_bytes = 16

        def __len__(self) -> int:
            return 2

        def regions(self) -> tuple[tuple[int, int], ...]:
            return ((0x1000, 16), (0x1010, 16))

    class Copies:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.submitted: list[tuple[list[tuple[int, list[tuple[int, int]]]], bool]] = []

        def copy_out(self, routes, _host):
            self.submitted.append((routes, True))
            return object()

        def copy_in(self, routes, _host):
            self.submitted.append((routes, False))
            return object()

    monkeypatch.setattr(staging_module, "PagePool", lambda *_args: HostPool())
    monkeypatch.setattr(staging_module, "PageCopies", Copies)
    cache = SimpleNamespace(spec=SimpleNamespace(layers=[0, 1]), count=4)
    layout = SimpleNamespace(
        fingerprint=object(),
        buffer_bytes=16,
        layer_ranges=[[(0, 8), (8, 8)]],
    )
    monkeypatch.setattr(
        staging_module,
        "PageLayout",
        SimpleNamespace(from_specs=lambda *_args: layout),
    )
    device = SimpleNamespace(placement=SimpleNamespace(chips=(0,)))
    staging = PageStaging([cache], device, 2, layout=layout)
    routes = {layer: LayerPageRoutes([1, 2], [0, 1]) for layer in (0, 1)}

    _ = staging.copy_pages(routes, to_host=True)
    assert staging.copies.submitted == [([(0, [(0, 1)]), (1, [(0, 2)])], True)]
    _ = staging.copy_pages(routes, to_host=False)
    assert staging.copies.submitted[-1] == ([(0, [(0, 1)]), (1, [(0, 2)])], False)


@pytest.mark.parametrize(
    ("start", "size", "count", "page_bytes", "indices", "expected"),
    [
        (0x1000, 32, 2, 8, None, (0x1000, 0x1008)),
        (0x2000, 40, 2, 8, (3, 1), (0x2018, 0x2008)),
    ],
)
def test_staging_addresses_use_one_contiguous_region(
    start: int,
    size: int,
    count: int,
    page_bytes: int,
    indices: tuple[int, ...] | None,
    expected: tuple[int, ...],
) -> None:
    from furiosa_opt_sglang.disaggregation.staging import staging_page_addresses

    assert staging_page_addresses(start, size, count, page_bytes, indices) == expected


def test_staging_addresses_reject_pages_outside_the_registered_region() -> None:
    from furiosa_opt_sglang.disaggregation.staging import staging_page_addresses

    with pytest.raises(ValueError, match="exceeds the registered region"):
        staging_page_addresses(0x1000, 16, 3, 8)
    with pytest.raises(ValueError, match="page IDs exceed"):
        staging_page_addresses(0x1000, 16, 1, 8, (2,))


def test_page_staging_coalesces_native_per_page_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    import furiosa_opt_models.serving.staging as staging_module
    from furiosa_opt_models.serving.staging import PageStaging

    class HostPool:
        buffer_bytes = 16

        def __len__(self) -> int:
            return 2

        def regions(self) -> tuple[tuple[int, int], ...]:
            return ((0x1000, 16), (0x1010, 16))

    monkeypatch.setattr(staging_module, "PagePool", lambda *_args: HostPool())
    monkeypatch.setattr(staging_module, "PageCopies", lambda *_args, **_kwargs: object())
    layout = SimpleNamespace(buffer_bytes=16, fingerprint="layout")
    monkeypatch.setattr(
        staging_module,
        "PageLayout",
        SimpleNamespace(from_specs=lambda *_args: layout),
    )
    cache = SimpleNamespace(spec=SimpleNamespace(layers=[0]), count=4)
    device = SimpleNamespace(placement=SimpleNamespace(chips=(0,)))
    staging = PageStaging([cache], device, 2, layout=layout)
    assert staging.regions() == ((0x1000, 16), (0x1010, 16))
    assert staging.region() == (0x1000, 32)


def test_page_staging_rejects_nonadjacent_native_page_regions() -> None:
    import furiosa_opt_models.serving.staging as staging_module
    from furiosa_opt_models.serving.staging import PageStaging

    class HostPool:
        buffer_bytes = 16

        def __len__(self) -> int:
            return 2

        def regions(self) -> tuple[tuple[int, int], ...]:
            return ((0x1000, 16), (0x1020, 16))

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(staging_module, "PagePool", lambda *_args: HostPool())
        monkeypatch.setattr(staging_module, "PageCopies", lambda *_args, **_kwargs: object())
        layout = SimpleNamespace(buffer_bytes=16, fingerprint="layout")
        monkeypatch.setattr(
            staging_module,
            "PageLayout",
            SimpleNamespace(from_specs=lambda *_args: layout),
        )
        cache = SimpleNamespace(spec=SimpleNamespace(layers=[0]), count=4)
        device = SimpleNamespace(placement=SimpleNamespace(chips=(0,)))
        staging = PageStaging([cache], device, 2, layout=layout)
        with pytest.raises(RuntimeError, match="not one adjacent allocation"):
            staging.region()


def test_invalid_page_routes_do_not_reserve_staging_pages() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool
    from furiosa_opt_sglang.disaggregation.staging import submit_packed_cache_pages

    leases = PageLeasePool(2)
    cache = SimpleNamespace(storages=[SimpleNamespace(spec=SimpleNamespace(layers=(0,)))])

    with pytest.raises(ValueError, match="nonnegative"):
        submit_packed_cache_pages(
            object(),
            object(),
            object(),
            cache,
            [-1],
            [0],
            leases,
            to_host=False,
        )

    assert leases.idle()
    available = leases.try_acquire(2)
    assert available is not None and available.pages == (0, 1)


def test_decode_scatter_keeps_the_host_page_until_dma_completes() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool
    from furiosa_opt_sglang.disaggregation.staging import submit_packed_cache_pages

    class Copy:
        finished = False
        waited = False

        def done(self) -> bool:
            return self.finished

        def wait(self) -> None:
            self.waited = True

    copy = Copy()
    leases = PageLeasePool(2)
    cache = SimpleNamespace(storages=[SimpleNamespace(spec=SimpleNamespace(layers=[1, 2]))])
    routes: list[tuple[dict[int, object], bool]] = []
    staging = SimpleNamespace(
        copy_pages=lambda pages, *, to_host: routes.append((pages, to_host)) or copy
    )
    handler = SimpleNamespace(_transfer_lock=threading.Lock(), _transfer_batches=set())
    request = SimpleNamespace(
        _staging_failed=False,
        req=SimpleNamespace(bootstrap_room="room"),
    )
    batch = submit_packed_cache_pages(
        handler, request, staging, cache, [7], [1], leases, to_host=False
    )
    handler._transfer_batches.add(batch)

    assert len(routes) == 1
    mapped, to_host = routes[0]
    assert not to_host
    assert set(mapped) == {1, 2}
    assert all(route.device_pages == (7,) for route in mapped.values())
    assert all(route.host_pages == (1,) for route in mapped.values())
    assert not batch.query()
    with pytest.raises(RuntimeError, match="transfer is active"):
        leases.release(batch._reservation)
    copy.finished = True
    assert batch.query()
    assert copy.waited
    assert leases.idle()


def test_nixl_pages_remain_leased_until_remote_transfer_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.disaggregation.nixl as nixl
    from furiosa_opt_models.serving.staging import PageLeasePool

    handle = object()
    cache = SimpleNamespace(
        storages=[SimpleNamespace(spec=SimpleNamespace(layers=[0, 1]))],
        pages=SimpleNamespace(chips=1, heads=2),
        page_size=16,
    )
    leases = PageLeasePool(2)
    copy = Mock()
    copy.wait.return_value = None
    staging = SimpleNamespace(
        page_bytes=16,
        capacity_pages=2,
        copy_pages=Mock(return_value=copy),
    )
    buffer = SimpleNamespace(
        attach_cache=Mock(return_value=staging),
        get_size=Mock(return_value=32),
        get_ptr=Mock(return_value=0x1000),
        lease_pool=leases,
    )
    agent = Mock()
    agent.get_xfer_descs.side_effect = lambda requests, _kind: requests.tolist()
    agent.initialize_xfer.return_value = handle
    agent.transfer.return_value = "DONE"
    manager = object.__new__(nixl.FuriosaNixlKVManager)
    manager.engine_cache = cache
    manager._staging_group = object()
    manager._staging_handles = {}
    manager._uncertain_staging_handles = {}
    manager._staging_handle_lock = threading.Lock()
    manager.decode_kv_args_table = {"peer": object()}
    manager.agent = agent

    settled = iter(((False, False), (True, False)))
    monkeypatch.setattr(
        nixl.NixlKVManager,
        "_await_handles",
        lambda _self, _handles, *, failure_seen: next(settled),
    )
    returned = manager.send_kvcache_staged(
        "peer", np.asarray([3]), 0x3000, 16, 0, 0, 1, 8, "done", buffer
    )

    assert returned is handle
    routes = staging.copy_pages.call_args.args[0]
    assert set(routes) == {0, 1}
    assert all(route.device_pages == (3,) for route in routes.values())
    assert not leases.idle()
    assert manager._await_handles([handle], failure_seen=False) == (False, False)
    assert not leases.idle()
    assert manager._await_handles([handle], failure_seen=False) == (True, False)
    assert leases.idle()


def _mooncake_staging_fixture(source_size: int = 32):
    import furiosa_opt_sglang.disaggregation.mooncake as mooncake
    from furiosa_opt_models.serving.staging import PageLeasePool

    cache = SimpleNamespace(
        storages=[SimpleNamespace(spec=SimpleNamespace(layers=[0, 1]))],
        pages=SimpleNamespace(chips=1, heads=2),
        page_size=16,
    )
    leases = PageLeasePool(2)
    copy = Mock()
    copy.wait.return_value = None
    staging = SimpleNamespace(page_bytes=16, copy_pages=Mock(return_value=copy))
    buffer = SimpleNamespace(
        attach_cache=Mock(return_value=staging),
        get_size=Mock(return_value=source_size),
        get_ptr=Mock(return_value=0x1000),
        lease_pool=leases,
    )
    manager = object.__new__(mooncake.FuriosaMooncakeKVManager)
    manager.engine_cache = cache
    manager.attn_tp_size = 1
    manager.kv_args = SimpleNamespace(
        kv_item_lens=[4, 4, 4, 4],
        kv_layer_ids=[],
    )
    manager._staging_group = object()
    manager.decode_kv_args_table = {"session": object()}
    manager._transfer_data = Mock(return_value=0)
    return manager, leases, buffer, staging


def test_mooncake_releases_pages_after_native_transfer_completion() -> None:
    manager, leases, buffer, staging = _mooncake_staging_fixture()

    assert (
        manager.send_kvcache_staged(
            "session",
            np.asarray([4]),
            0x3000,
            16,
            0,
            1,
            4,
            [],
            buffer,
        )
        == 0
    )

    manager._transfer_data.assert_called_once_with("session", [(0x1000, 0x3000, 16)])
    assert set(staging.copy_pages.call_args.args[0]) == {0, 1}
    assert leases.idle()


@pytest.mark.parametrize(
    ("peer_geometry", "error"),
    [
        ({"dst_attn_tp_size": 2}, NotImplementedError),
        ({"dst_kv_item_len": 8}, ValueError),
        ({"dst_layer_ids": [0, 1]}, NotImplementedError),
        ({"dst_slot_layer_ids": [0]}, NotImplementedError),
    ],
)
def test_mooncake_rejects_nonidentity_peer_geometry_before_leasing(
    peer_geometry: dict[str, object], error: type[Exception]
) -> None:
    manager, leases, buffer, staging = _mooncake_staging_fixture()
    geometry: dict[str, object] = {
        "dst_tp_rank": 0,
        "dst_attn_tp_size": 1,
        "dst_kv_item_len": 4,
        "dst_layer_ids": [],
        "staging_buffer": buffer,
    }
    geometry.update(peer_geometry)

    with pytest.raises(error):
        manager.send_kvcache_staged("session", np.asarray([4]), 0x3000, 16, **geometry)

    assert leases.idle()
    staging.copy_pages.assert_not_called()
    manager._transfer_data.assert_not_called()


@pytest.mark.parametrize(("source_size", "destination_size"), [(16, 32), (32, 16)])
def test_mooncake_oversized_chunk_does_not_acquire_a_lease(
    source_size: int, destination_size: int
) -> None:
    manager, leases, buffer, staging = _mooncake_staging_fixture(source_size)

    with pytest.raises(ValueError, match="staging bytes"):
        manager.send_kvcache_staged(
            "session",
            np.asarray([4, 5]),
            0x3000,
            destination_size,
            0,
            1,
            4,
            [],
            buffer,
        )

    assert leases.idle()
    staging.copy_pages.assert_not_called()
    manager._transfer_data.assert_not_called()


def test_mooncake_temporary_lease_exhaustion_does_not_leak_admission() -> None:
    manager, leases, buffer, staging = _mooncake_staging_fixture()
    occupied = leases.try_acquire(2)
    assert occupied is not None

    with pytest.raises(RuntimeError, match="already in use"):
        manager.send_kvcache_staged("session", np.asarray([4]), 0x3000, 16, 0, 1, 4, [], buffer)

    assert not leases.idle()
    staging.copy_pages.assert_not_called()
    manager._transfer_data.assert_not_called()
    leases.release(occupied)

    assert (
        manager.send_kvcache_staged("session", np.asarray([4]), 0x3000, 16, 0, 1, 4, [], buffer)
        == 0
    )
    assert leases.idle()
