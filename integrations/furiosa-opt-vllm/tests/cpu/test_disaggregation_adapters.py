from __future__ import annotations

from operator import setitem
from types import SimpleNamespace
from typing import Any, cast

import pytest


def test_staged_request_tracks_framework_blocks_in_bounded_pages() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool, TransferKind
    from furiosa_opt_vllm.disaggregation.nixl import _map_page_ids, _StagedRequest

    leases = PageLeasePool(4)
    reservation = leases.reserve([1, 2, 3])
    request = _StagedRequest.create(reservation, groups=2, source=True)
    request.add(([10, 11], [20]))
    first = request.map(([10, 11], [20]))

    request.add(([10, 11, 11], [20]))
    assert request.map(([10, 11], [20])) == first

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

    leases.begin(reservation, TransferKind.TRANSPORT)
    with pytest.raises(RuntimeError, match="transfer is active"):
        leases.release(reservation)
    leases.finish(reservation, TransferKind.TRANSPORT)
    leases.release(reservation)
    assert leases.idle()


def test_staged_request_appends_decode_allocations_without_rescanning_prefix() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool
    from furiosa_opt_vllm.disaggregation.nixl import _StagedRequest

    class TailOnly(list[int]):
        def __getitem__(self, index):
            if isinstance(index, slice):
                assert index.start is not None and index.start >= 2
            else:
                assert index >= 2
            return super().__getitem__(index)

    reservation = PageLeasePool(3).reserve((0, 1, 2))
    request = _StagedRequest.create(reservation, groups=1, source=True)
    request.add(([10, 11],))
    request.add((TailOnly([10, 11]),), append_only=True)
    request.add((TailOnly([10, 11, 12]),), append_only=True)

    assert request.map(([10, 11, 12],)) == ([0, 1, 2],)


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
    with pytest.raises(TypeError):
        setitem(cast(Any, staged.device_pages_by_layer), 4, object())
    with pytest.raises(TypeError):
        setitem(cast(Any, staged.staging_pages_by_group[0]), 0, 10)
    staging.finish_copy(staged)
    staging.begin_send(staged)
    with pytest.raises(RuntimeError, match="transfer is active"):
        leases.release(staged.reservation)
    staging.finish_send(staged)
    assert leases.idle()


def test_vllm_staging_refuses_multichip_cache_layout() -> None:
    from furiosa_opt_vllm.disaggregation.staging import CacheStaging

    runner = SimpleNamespace(
        loaded=SimpleNamespace(
            decoder=SimpleNamespace(device=SimpleNamespace(placement=SimpleNamespace(chips=(0, 1))))
        )
    )
    with pytest.raises(ValueError, match="requires one engine chip per worker"):
        CacheStaging(runner, (object(),), SimpleNamespace(), 64)


def test_nixl_worker_config_uses_bounded_staging_page_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import dataclass

    import furiosa_opt_vllm.disaggregation.nixl as nixl

    @dataclass
    class CacheConfig:
        num_blocks: int

    cache_config = CacheConfig(num_blocks=24_879)
    monkeypatch.setattr(nixl, "nixl_staging_budget_bytes", lambda _config: 128)
    monkeypatch.setattr(
        nixl.CacheStaging,
        "configured_capacity",
        lambda _config, _budget_bytes: (64, 36),
    )

    worker_config = nixl._worker_cache_config(object(), cache_config)

    assert cache_config.num_blocks == 24_879
    assert worker_config.num_blocks == 36


def test_nixl_receive_failure_keeps_pages_until_vllm_reports_terminal_receive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.disaggregation.nixl as nixl
    from furiosa_opt_models.serving.staging import PageLeasePool

    monkeypatch.setattr(
        nixl.NixlPullConnectorScheduler,
        "update_connector_output",
        lambda *_args: None,
    )
    leases = PageLeasePool(1)
    reservation = leases.try_acquire(1)
    assert reservation is not None
    scheduler = object.__new__(nixl.BoundedNixlPullScheduler)
    scheduler._staging_pages = leases
    scheduler._staged_requests = {
        "request": nixl._StagedRequest.create(reservation, groups=1, source=False)
    }
    scheduler._pending_receive_reservations = {}

    scheduler.update_connector_output(
        SimpleNamespace(
            finished_sending=set(),
            finished_recving=set(),
            failed_recving={"request"},
        )
    )
    assert not leases.idle()

    scheduler.update_connector_output(
        SimpleNamespace(
            finished_sending=set(),
            finished_recving={"request"},
            failed_recving={"request"},
        )
    )
    assert leases.idle()


def test_vllm_nixl_worker_uses_transfer_layout_and_cpu_staging() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
        NixlPushConnectorWorker,
    )

    from furiosa_opt_vllm.disaggregation.nixl_worker import (
        FURIOSA_NIXL_TRANSFER_LAYOUT,
        FuriosaNixlPullConnectorWorker,
        FuriosaNixlPushConnectorWorker,
    )

    worker = object.__new__(FuriosaNixlPullConnectorWorker)
    worker.transfer_layout_name = FURIOSA_NIXL_TRANSFER_LAYOUT
    worker.num_blocks = 7

    assert worker.backend_name == FURIOSA_NIXL_TRANSFER_LAYOUT
    worker._sync_block_size_with_kernel()
    assert worker._logical_num_blocks == 7
    assert (
        FuriosaNixlPullConnectorWorker._read_blocks_for_req
        is NixlPullConnectorWorker._read_blocks_for_req
    )
    assert (
        FuriosaNixlPushConnectorWorker._do_start_push_kv
        is NixlPushConnectorWorker._do_start_push_kv
    )
    assert FuriosaNixlPushConnectorWorker._supports_pp_hma is False

    worker.device_type = "furiosa"
    worker.kv_buffer_device = "cpu"
    worker._validate_nixl_buffer_device()
    worker.kv_buffer_device = "cuda"
    with pytest.raises(RuntimeError, match="furiosa with cuda kv_buffer is not supported"):
        worker._validate_nixl_buffer_device()


def test_nixl_page_conversion_matches_coordinate_encoded_layout() -> None:
    import torch

    from furiosa_opt_vllm.disaggregation.nixl import (
        _engine_pages_to_nixl,
        _nixl_pages_to_engine,
    )

    pages, tokens, heads, width = 2, 3, 2, 4
    engine = torch.empty((pages, tokens, 2, heads, width), dtype=torch.int64)
    for page in range(pages):
        for token in range(tokens):
            for key_value in range(2):
                for head in range(heads):
                    for column in range(width):
                        engine[page, token, key_value, head, column] = (
                            page * 10000 + token * 1000 + key_value * 100 + head * 10 + column
                        )

    nixl = torch.empty((pages, heads, tokens, 2 * width), dtype=torch.int64)
    _engine_pages_to_nixl(engine, nixl)
    for page in range(pages):
        for head in range(heads):
            for token in range(tokens):
                for column in range(width):
                    assert nixl[page, head, token, column] == engine[page, token, 0, head, column]
                    assert (
                        nixl[page, head, token, width + column]
                        == engine[page, token, 1, head, column]
                    )

    restored = torch.empty_like(engine)
    _nixl_pages_to_engine(nixl, restored)
    assert torch.equal(restored, engine)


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


def test_prepare_preserves_offloading_first_multi_connector_order() -> None:
    from vllm.config import KVTransferConfig

    from furiosa_opt_vllm.decoder.offloading import CONNECTOR, CONNECTOR_MODULE
    from furiosa_opt_vllm.disaggregation.transfer import NIXL_MODULE, prepare, supports_transfer

    config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": CONNECTOR,
                    "kv_connector_module_path": CONNECTOR_MODULE,
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"cpu_bytes_to_use": 1},
                },
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_consumer",
                    "kv_buffer_device": "cpu",
                },
            ]
        },
    )
    transfer = SimpleNamespace(
        kv_transfer_config=config,
        cache_config=SimpleNamespace(kv_offloading_size=1, kv_offloading_backend="native"),
    )

    prepare(transfer)

    connectors = config.kv_connector_extra_config["connectors"]
    assert [connector["kv_connector"] for connector in connectors] == [
        CONNECTOR,
        "NixlConnector",
    ]
    assert connectors[1]["kv_connector_module_path"] == NIXL_MODULE
    assert connectors[0]["kv_connector_extra_config"]["cpu_bytes_to_use"] == 1 << 30
    assert supports_transfer(config)
    assert transfer.cache_config.kv_offloading_size is None


def test_mooncake_connector_initializes_receive_capacity_from_cache_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.disaggregation.mooncake as mooncake
    import furiosa_opt_vllm.disaggregation.staging as staging

    def initialize_parent(self, _config, _role, _cache_config) -> None:
        self.connector_worker = None
        self.connector_scheduler = object()

    monkeypatch.setattr(mooncake._MooncakeConnector, "__init__", initialize_parent)
    monkeypatch.setattr(mooncake, "mooncake_staging_budget_bytes", lambda _config: 128)
    monkeypatch.setattr(
        staging,
        "layer_spec",
        lambda _group, _layer: SimpleNamespace(page_size_bytes=64),
    )
    cache_config = SimpleNamespace(
        num_blocks=12,
        kv_cache_groups=[SimpleNamespace(layer_names=("layers.0", "layers.1"))],
    )

    vllm_config = object()
    connector = mooncake.FuriosaMooncakeConnector(vllm_config, object(), cache_config)

    assert connector.vllm_config is vllm_config
    assert connector._receive_pages is not None
    assert connector._receive_pages.capacity_pages == 1


def test_mooncake_preserves_pending_token_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    import furiosa_opt_vllm.disaggregation.mooncake as mooncake

    monkeypatch.setattr(
        mooncake._MooncakeConnector,
        "get_num_new_matched_tokens",
        lambda *_args: (None, False),
    )
    connector = object.__new__(mooncake.FuriosaMooncakeConnector)
    connector._receive_pages = None

    assert connector.get_num_new_matched_tokens(object(), 0) == (None, False)


def test_mooncake_uses_furiosa_logical_device_id_only_during_upstream_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    import furiosa_opt_vllm.disaggregation.mooncake as mooncake

    def original() -> int:
        return 7

    monkeypatch.setattr(torch.accelerator, "current_device_index", original)
    observed: list[int] = []
    observed_backends: list[list[object]] = []

    def original_backends(config: object) -> list[object]:
        return [config]

    monkeypatch.setattr(mooncake.mooncake, "get_current_attn_backends", original_backends)

    def initialize_parent(self, _config, _role, _cache_config) -> None:
        observed.append(torch.accelerator.current_device_index())
        observed_backends.append(mooncake.mooncake.get_current_attn_backends(_config))
        self.connector_worker = None
        self.connector_scheduler = None

    monkeypatch.setattr(mooncake._MooncakeConnector, "__init__", initialize_parent)

    mooncake.FuriosaMooncakeConnector(object(), object(), object())

    assert observed == [0]
    assert observed_backends == [[]]
    assert mooncake.mooncake.get_current_attn_backends is original_backends
    assert torch.accelerator.current_device_index is original
    assert torch.accelerator.current_device_index() == 7
