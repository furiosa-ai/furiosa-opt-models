"""The host-page adapter contract requires the system DMA heap."""

import pytest


@pytest.mark.feature("KV cache offloading")
def test_native_storage_contract_reads_engine_host_pages() -> None:
    import torch
    from sglang.srt.mem_cache.hicache_storage import (
        HiCacheStorage,
        PoolName,
        PoolTransfer,
    )
    from sglang.srt.mem_cache.pool_host import HostKVCache

    from furiosa_opt_models.cache_transfer import PagePool
    from furiosa_opt_sglang.decoder.cache.offload.adapter import Host

    class PageStorage(HiCacheStorage):
        """Test backend using only SGLang's standard HostKVCache and batch APIs."""

        def __init__(self) -> None:
            self.values: dict[str, bytes] = {}

        def get(self, key, target_location=None, target_sizes=None):
            payload = self.values.get(key)
            if payload is None:
                return None
            if target_location is None:
                return torch.frombuffer(bytearray(payload), dtype=torch.uint8)
            target = target_location.view(torch.uint8).reshape(-1)
            target.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
            return target_location

        def batch_get(self, keys, target_locations=None, target_sizes=None):
            locations = target_locations if target_locations is not None else [None] * len(keys)
            return [self.get(key, target) for key, target in zip(keys, locations, strict=True)]

        def set(self, key, value=None, target_location=None, target_sizes=None):
            if value is None:
                return False
            self.values[key] = bytes(value.contiguous().view(torch.uint8).reshape(-1).numpy())
            return True

        def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
            if values is None:
                return False
            return all(self.set(key, value) for key, value in zip(keys, values, strict=True))

        def exists(self, key):
            return key in self.values

        def batch_set_v2(self, transfers, extra_info=None):
            results = {}
            for transfer in transfers:
                pool = self.registered_pools[transfer.name]
                offsets = transfer.host_indices.reshape(-1)[:: pool.page_size].tolist()
                statuses = []
                for key, offset in zip(transfer.keys, offsets, strict=True):
                    page = pool.get_data_page(offset)
                    try:
                        statuses.append(self.set(key, page))
                    finally:
                        del page
                results[transfer.name] = statuses
            return results

        def batch_get_v2(self, transfers, extra_info=None):
            results = {}
            for transfer in transfers:
                pool = self.registered_pools[transfer.name]
                offsets = transfer.host_indices.reshape(-1)[:: pool.page_size].tolist()
                statuses = []
                for key, offset in zip(transfer.keys, offsets, strict=True):
                    target = pool.get_dummy_flat_data_page()
                    try:
                        value = self.get(key, target)
                        if value is None:
                            statuses.append(False)
                        else:
                            pool.set_from_flat_data_page(offset, value)
                            statuses.append(True)
                    finally:
                        del target
                results[transfer.name] = statuses
            return results

    host = Host.__new__(Host)
    host.page_size = 4
    host.page_num = 2
    host.dtype = torch.uint8
    host.host_cache = PagePool(12, 2)
    expected = bytes(range(12))
    with host.host_cache.buffer(1).access() as page:
        page[:] = expected

    storage = PageStorage()
    assert isinstance(host, HostKVCache)
    storage.register_mem_host_pool_v2(host, PoolName.KV)
    transfer = PoolTransfer(
        name=PoolName.KV,
        host_indices=torch.tensor([4, 5, 6, 7]),
        keys=["native-host-page"],
    )
    assert storage.batch_set_v2([transfer]) == {PoolName.KV: [True]}
    with host.host_cache.buffer(1).access() as page:
        page[:] = bytes(len(page))
    assert storage.batch_get_v2([transfer]) == {PoolName.KV: [True]}
    with host.host_cache.buffer(1).access() as page:
        assert bytes(page) == expected
