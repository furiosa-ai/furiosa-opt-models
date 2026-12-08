from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest


def _manager(nixl, cache, pool, agent):
    manager = object.__new__(nixl.FuriosaNixlKVManager)
    manager.engine_cache = cache
    manager._staging_group = object()
    manager._staging_handles = {}
    manager._staging_handle_lock = threading.Lock()
    manager.decode_kv_args_table = {"decode": SimpleNamespace(_furiosa_staging_segments=None)}
    manager.agent = agent
    return manager


def test_nixl_staging_keeps_host_pages_until_transport_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.nixl as nixl

    reservation, handle = object(), object()
    cache = SimpleNamespace(
        storage=SimpleNamespace(layers=[object(), object()]),
        pages=SimpleNamespace(chips=1),
    )
    pool = Mock()
    pool.layout = SimpleNamespace(page_bytes=8)
    pool.try_acquire.return_value = reservation
    pool.begin_transport.return_value = [0x1000, 0x2000]
    pool.copy_pages.return_value.wait.return_value = None
    agent = Mock()
    agent.get_xfer_descs.side_effect = lambda requests, _kind: requests.tolist()
    agent.initialize_xfer.return_value = handle
    agent.transfer.return_value = "DONE"
    manager = _manager(nixl, cache, pool, agent)
    staging = SimpleNamespace(
        attach_cache=Mock(return_value=pool),
        get_size=Mock(return_value=32),
    )
    settled = iter(((False, False), (True, False)))
    monkeypatch.setattr(
        nixl.NixlKVManager,
        "_await_handles",
        lambda _self, _handles, *, failure_seen: next(settled),
    )

    returned = manager.send_kvcache_staged(
        "decode", np.asarray([3, 5]), 0x4000, 16, 0, 0, 1, 8, "notify", staging
    )

    assert returned is handle
    pool.copy_pages.assert_called_once_with(
        cache, {0: [3, 5], 1: [3, 5]}, reservation, to_host=True
    )
    assert [entry.args[0].tolist() for entry in agent.get_xfer_descs.call_args_list] == [
        [[4096, 8, 0], [8192, 8, 0]],
        [[16384, 8, 0], [16392, 8, 0]],
    ]
    agent.initialize_xfer.assert_called_once_with(
        "WRITE",
        [[4096, 8, 0], [8192, 8, 0]],
        [[16384, 8, 0], [16392, 8, 0]],
        "decode",
        b"notify",
    )

    assert manager._await_handles([handle], failure_seen=False) == (False, False)
    with pytest.raises(RuntimeError, match="transfers pending"):
        manager.ensure_staging_quiescent()
    pool.complete_transport.assert_not_called()
    pool.release.assert_not_called()

    assert manager._await_handles([handle], failure_seen=False) == (True, False)
    manager.ensure_staging_quiescent()
    pool.complete_transport.assert_called_once_with(reservation)
    pool.release.assert_called_once_with(reservation)


def test_nixl_staging_releases_pages_when_transport_submission_fails() -> None:
    import furiosa_opt_sglang.nixl as nixl

    reservation = object()
    cache = SimpleNamespace(
        storage=SimpleNamespace(layers=[object()]),
        pages=SimpleNamespace(chips=1),
    )
    pool = Mock()
    pool.layout = SimpleNamespace(page_bytes=8)
    pool.try_acquire.return_value = reservation
    pool.begin_transport.return_value = [0x1000]
    pool.copy_pages.return_value.wait.return_value = None
    agent = Mock()
    agent.get_xfer_descs.side_effect = lambda requests, _kind: requests.tolist()
    agent.initialize_xfer.return_value = object()
    agent.transfer.return_value = "ERR"
    manager = _manager(nixl, cache, pool, agent)
    staging = SimpleNamespace(
        attach_cache=Mock(return_value=pool),
        get_size=Mock(return_value=8),
    )

    with pytest.raises(RuntimeError, match="could not post"):
        manager.send_kvcache_staged(
            "decode", np.asarray([3]), 0x4000, 8, 0, 0, 1, 8, "notify", staging
        )

    assert pool.complete_transport.call_args_list == [call(reservation)]
    assert pool.release.call_args_list == [call(reservation)]
    assert manager._staging_handles == {}
