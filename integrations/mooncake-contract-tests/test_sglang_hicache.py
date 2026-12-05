from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from uuid import uuid4

import torch
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig

from furiosa_opt_sglang.mooncake import FuriosaHiCacheMooncake
from support import (
    GLOBAL_SEGMENT_BYTES,
    PAGE_BYTES,
    PinnedPage,
    contents_slot,
    device_to_host,
    fill_slot,
    host_to_device,
    open_device,
    pinned_page,
)


class _EngineHostPool:
    def __init__(self, page: PinnedPage) -> None:
        self.host_cache = page.host_cache
        self.page_size = 1
        self.page_num = page.slots
        self.layout = SimpleNamespace(layer_ranges=[[(0, PAGE_BYTES)]])
        self.dtype = torch.bfloat16
        self.layer_num = 1
        self.start_layer = 0
        self.end_layer = 1
        self.kv_buffer = None


def _backend(
    stack: ExitStack,
    page: PinnedPage,
    master: str,
    model_name: str,
) -> FuriosaHiCacheMooncake:
    storage_config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
        extra_config={
            "master_server_address": master,
            "metadata_server": "P2PHANDSHAKE",
            "protocol": "tcp",
            "device_name": "",
            "global_segment_size": GLOBAL_SEGMENT_BYTES,
            "local_hostname": "127.0.0.1",
            "standalone_storage": False,
            "check_server": False,
        },
    )
    backend = FuriosaHiCacheMooncake(storage_config)
    stack.callback(backend.store.close)
    stack.callback(backend.close)
    backend.register_mem_pool_host(_EngineHostPool(page))
    return backend


def test_sglang_hicache_round_trips_registered_engine_pages(mooncake_master) -> None:
    from furiosa_opt_sglang.decoder import PES

    with ExitStack() as stack:
        device = open_device(PES)
        writer_page = pinned_page(device, slots=2)
        reader_page = pinned_page(device, slots=2)
        namespace = f"mooncake-contract-{uuid4().hex}"
        writer = _backend(stack, writer_page, mooncake_master, namespace)
        reader = _backend(stack, reader_page, mooncake_master, namespace)
        keys = [f"sglang-hicache-{namespace}-{index}" for index in range(2)]
        indices = torch.tensor([0, 1], dtype=torch.int64)
        expected = (71, 72)

        for index, value in enumerate(expected):
            fill_slot(writer_page, index, value)
            host_to_device(writer_page, index)
            fill_slot(writer_page, index, 0)
            device_to_host(writer_page, index)
            assert contents_slot(writer_page, index) == bytes([value]) * PAGE_BYTES

        assert writer.batch_set_v1(keys, indices) == [True, True]
        assert reader.batch_exists(keys) == len(keys)
        assert reader.batch_get_v1(keys, indices) == [True, True]
        for index, value in enumerate(expected):
            host_to_device(reader_page, index)
            fill_slot(reader_page, index, 0)
            device_to_host(reader_page, index)
            assert contents_slot(reader_page, index) == bytes([value]) * PAGE_BYTES
