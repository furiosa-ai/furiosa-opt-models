from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_staged_request_tracks_framework_blocks_in_bounded_pages() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool
    from furiosa_opt_vllm.disaggregation.nixl import _map_page_ids, _StagedRequest

    leases = PageLeasePool(4)
    reservation = leases.reserve([1, 2, 3])
    request = _StagedRequest.create(reservation, groups=2, source=True)
    request.add(([10, 11], [20]))
    first = request.map(([10, 11], [20]))

    request.add(([10, 11, 12], [21]))
    extended = request.map(([10, 11, 12], [21]))

    assert first[0][:2] == extended[0][:2]
    assert all(page in reservation.pages for group in extended for page in group)
    assert _map_page_ids(
        (dict(request.pages_by_group[0]), dict(request.pages_by_group[1])), ((12,), (21,))
    ) == (
        [extended[0][-1]],
        [extended[1][0]],
    )

    leases.begin(reservation, transport=True)
    with pytest.raises(RuntimeError, match="active transfer"):
        leases.release(reservation)
    leases.finish(reservation, transport=True)
    leases.release(reservation)
    assert leases.idle()


def test_mooncake_page_lease_spans_copy_and_transport() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool
    from furiosa_opt_vllm.disaggregation.mooncake import _CacheStaging

    class Layer:
        index = 4
        group = 0

    class Copy:
        def wait(self) -> None:
            pass

    leases = PageLeasePool(2)
    copy = Copy()
    seen: list[tuple[dict[int, object], bool]] = []

    def copy_pages(routes: dict[int, object], *, to_host: bool) -> Copy:
        seen.append((routes, to_host))
        return copy

    bridge = SimpleNamespace(
        capacity_pages=2,
        layers={"layers.4": Layer()},
        copy_pages=copy_pages,
    )
    staging = object.__new__(_CacheStaging)
    staging.cache = bridge
    staging.pool = bridge
    staging.leases = leases
    staging.layers = bridge.layers
    staging.group_count = 1

    staged, submitted_copy = staging.try_stage_copy([[12]])
    assert submitted_copy is copy
    assert seen == [(staged.device_pages_by_layer, True)]
    assert staged.device_pages_by_layer[4].device_pages == (12,)
    assert staged.device_pages_by_layer[4].host_pages == staged.reservation.pages
    staging.finish_copy(staged)
    staging.begin_send(staged)
    with pytest.raises(RuntimeError, match="active transfer"):
        leases.release(staged.reservation)
    staging.finish_send(staged)
    assert leases.idle()


def test_transfer_config_accepts_one_native_remote_connector_and_optional_offloader() -> None:
    from furiosa_opt_vllm.disaggregation.transfer import (
        MOONCAKE_MODULE,
        NIXL_MODULE,
        prepare,
        supports_transfer,
    )

    for connector, module in (
        ("NixlConnector", NIXL_MODULE),
        ("MooncakeConnector", MOONCAKE_MODULE),
    ):
        config = SimpleNamespace(
            kv_connector=connector,
            kv_connector_module_path=None,
            kv_connector_extra_config={},
        )
        transfer = SimpleNamespace(
            kv_transfer_config=config,
            cache_config=SimpleNamespace(kv_offloading_size=None, kv_offloading_backend="native"),
        )
        prepare(transfer)
        assert config.kv_connector_module_path == module
        assert supports_transfer(config)

    assert not supports_transfer(
        {
            "kv_connector": "MultiConnector",
            "kv_connector_extra_config": {
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_connector_module_path": NIXL_MODULE},
                    {
                        "kv_connector": "MooncakeConnector",
                        "kv_connector_module_path": MOONCAKE_MODULE,
                    },
                ]
            },
        }
    )


def test_native_offloader_composes_with_one_remote_connector() -> None:
    from vllm.config import KVTransferConfig

    from furiosa_opt_vllm.disaggregation.transfer import MOONCAKE_MODULE, prepare, supports_transfer

    config = KVTransferConfig(
        kv_connector="MooncakeConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config={"mooncake_protocol": "tcp"},
    )
    transfer = SimpleNamespace(
        kv_transfer_config=config,
        cache_config=SimpleNamespace(kv_offloading_size=1, kv_offloading_backend="native"),
    )

    prepare(transfer)

    composed = transfer.kv_transfer_config
    assert composed.kv_connector == "MultiConnector"
    connectors = composed.kv_connector_extra_config["connectors"]
    assert len(connectors) == 2
    assert connectors[0]["kv_connector"] == "MooncakeConnector"
    assert connectors[0]["kv_connector_module_path"] == MOONCAKE_MODULE
    assert connectors[1]["kv_connector"] == "RNGDOffloadingConnector"
    assert supports_transfer(composed)
    assert transfer.cache_config.kv_offloading_size is None
