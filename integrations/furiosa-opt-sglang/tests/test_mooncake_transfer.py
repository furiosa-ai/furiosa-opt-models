from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest


def _manager(mooncake, pool, staging, *, transfer_result: int = 0):
    from furiosa_opt_sglang.staging import StagingSegments

    manager = object.__new__(mooncake.FuriosaMooncakeKVManager)
    cache = SimpleNamespace(
        storage=SimpleNamespace(layers=[object(), object()]),
        pages=SimpleNamespace(chips=1),
    )
    manager.engine_cache = cache
    manager._staging_group = object()
    manager.decode_kv_args_table = {
        "session": SimpleNamespace(
            _furiosa_staging_segments=StagingSegments(((0x4000, 8), (0x8000, 8)))
        )
    }
    manager._transfer_data = Mock(return_value=transfer_result)
    staging.attach_cache.return_value = pool
    return manager, cache


def _pool(reservation: object) -> Mock:
    pool = Mock()
    pool.layout = SimpleNamespace(page_bytes=8)
    pool.try_acquire.return_value = reservation
    pool.copy_pages.return_value.wait.return_value = None
    pool.begin_transport.return_value = [0x1000, 0x2000]
    return pool


def test_mooncake_staging_copies_selected_pages_to_segmented_peer() -> None:
    import furiosa_opt_sglang.mooncake_transfer as mooncake

    reservation = object()
    pool = _pool(reservation)
    staging = SimpleNamespace(attach_cache=Mock(), get_size=Mock(return_value=16))
    manager, cache = _manager(mooncake, pool, staging)

    result = manager.send_kvcache_staged(
        "session",
        np.asarray([3, 5]),
        0x4000,
        16,
        0,
        1,
        8,
        [0, 1],
        staging_buffer=staging,
    )

    assert result == 0
    pool.copy_pages.assert_called_once_with(
        cache, {0: [3, 5], 1: [3, 5]}, reservation, to_host=True
    )
    manager._transfer_data.assert_called_once_with(
        "session", [(0x1000, 0x4000, 8), (0x2000, 0x8000, 8)]
    )
    pool.complete_transport.assert_called_once_with(reservation)
    pool.release.assert_called_once_with(reservation)


def test_mooncake_staging_releases_pages_when_store_transfer_fails() -> None:
    import furiosa_opt_sglang.mooncake_transfer as mooncake

    reservation = object()
    pool = _pool(reservation)
    staging = SimpleNamespace(attach_cache=Mock(), get_size=Mock(return_value=16))
    manager, _cache = _manager(mooncake, pool, staging, transfer_result=1)

    with pytest.raises(RuntimeError, match="transfer failed with status 1"):
        manager.send_kvcache_staged(
            "session",
            np.asarray([3, 5]),
            0x4000,
            16,
            0,
            1,
            8,
            [0, 1],
            staging_buffer=staging,
        )

    assert pool.complete_transport.call_args_list == [call(reservation)]
    assert pool.release.call_args_list == [call(reservation)]
