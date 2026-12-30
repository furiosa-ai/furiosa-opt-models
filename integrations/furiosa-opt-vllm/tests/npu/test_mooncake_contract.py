from __future__ import annotations

import time
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
from integrations.conftest import Device
from integrations.mooncake_contracts.support import (
    PAGE_BYTES,
    PinnedPage,
    contents_slot,
    device_to_host,
    fill_slot,
    host_to_device,
    pinned_page,
    write_vllm_mooncake_config,
)
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.base import JobResult, TransferJob
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

import furiosa_opt_models as engine
from furiosa_opt_models.cache_transfer import PageLayout


def _spec(engine_id: str) -> Any:
    from furiosa_opt_vllm.decoder.cache.offload.spec import FuriosaOffloadingSpec

    config = OffloadingConfig(
        groups=(OffloadingGroupConfig(tokens_per_block=1, layer_names=("layers.0",), group_id=0),),
        worker_kv_bytes_per_block=PAGE_BYTES,
        enable_kv_cache_events=False,
        extra_config={
            "cpu_bytes_to_use": CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT,
            "secondary_tiers": [{"type": "mooncake"}],
        },
        engine_id=engine_id,
        model=OffloadingModelConfig(name="mooncake-contract", dtype="bfloat16"),
        cache=OffloadingCacheConfig(tokens_per_hash=1, blocks_per_chunk=2),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
        kv_cache_layout="page_first",
    )
    return FuriosaOffloadingSpec(config)


def _tier(
    stack: ExitStack,
    page: PinnedPage,
    engine_id: str,
) -> Any:
    from furiosa_opt_vllm.decoder.cache.offload import pool as host_pools
    from furiosa_opt_vllm.decoder.cache.offload.mooncake import FuriosaMooncakeTierManager
    from furiosa_opt_vllm.decoder.cache.offload.pool import FilePageSegment

    host_pools.register(
        engine_id,
        page.host_cache,
        (FilePageSegment(host_offset=0, page_bytes=PAGE_BYTES),),
        PageLayout.of(
            [
                SimpleNamespace(
                    spec=engine.decoder.cache.Spec.Paged([0], 1, PAGE_BYTES), count=page.slots
                )
            ],
            1,
        ).fingerprint,
    )
    stack.callback(host_pools.unregister, engine_id, page.host_cache)
    tiering = _spec(engine_id).get_manager()
    stack.callback(tiering.shutdown)
    assert isinstance(tiering, TieringOffloadingManager)
    assert len(tiering.secondary_tiers) == 1
    tier = tiering.secondary_tiers[0]
    assert isinstance(tier, FuriosaMooncakeTierManager)
    return tier


def _wait_for_job(tier: Any, job_id: int) -> JobResult:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        for result in tier.get_finished_jobs():
            if result.job_id == job_id:
                return result
        time.sleep(0.01)
    raise TimeoutError(f"vLLM Mooncake tier did not finish job {job_id}")


def _job(job_id: int, key: OffloadKey, *, promotion: bool) -> TransferJob:
    return TransferJob(
        job_id=job_id,
        keys=[key],
        chunk_ids=np.array([0], dtype=np.int32),
        is_promotion=promotion,
        req_context=ReqContext(req_id=f"mooncake-{job_id}"),
    )


@pytest.mark.mooncake_contract
@pytest.mark.feature("KV cache offloading")
def test_vllm_tiering_round_trips_registered_engine_pages(
    mooncake_master: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with Device.open(1) as lease, lease.bind():
        _round_trip(mooncake_master, tmp_path, monkeypatch, lease.chips)


def _round_trip(
    mooncake_master: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    chips: tuple[int, ...],
) -> None:
    from furiosa_opt_vllm.decoder import PES

    with ExitStack() as stack:
        device = engine.Device(engine.Placement(chips, PES))
        writer_page = pinned_page(device, slots=2)
        reader_page = pinned_page(device, slots=2)
        config_path = tmp_path / "mooncake.json"
        write_vllm_mooncake_config(config_path, mooncake_master)
        monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config_path))

        writer = _tier(stack, writer_page, f"vllm-writer-{uuid4().hex}")
        reader = _tier(stack, reader_page, f"vllm-reader-{uuid4().hex}")
        key = OffloadKey(b"vllm-tiering-contract")
        expected = (53, 54)

        for index, value in enumerate(expected):
            fill_slot(writer_page, index, value)
            host_to_device(writer_page, index)
            fill_slot(writer_page, index, 0)
            device_to_host(writer_page, index)
            assert contents_slot(writer_page, index) == bytes([value]) * PAGE_BYTES

        writer.submit_store(_job(101, key, promotion=False))
        stored = _wait_for_job(writer, 101)
        assert stored.success

        reader.submit_load(_job(102, key, promotion=True))
        loaded = _wait_for_job(reader, 102)
        assert loaded.success
        for index, value in enumerate(expected):
            host_to_device(reader_page, index)
            fill_slot(reader_page, index, 0)
            device_to_host(reader_page, index)
            assert contents_slot(reader_page, index) == bytes([value]) * PAGE_BYTES
