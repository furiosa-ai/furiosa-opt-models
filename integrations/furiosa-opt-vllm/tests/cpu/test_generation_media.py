from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast, final

import pytest
import torch

import furiosa_opt_engine as engine
from furiosa_opt_vllm.batch import Call, Row
from furiosa_opt_vllm.generation import paged
from furiosa_opt_vllm.generation.gemma4_media import spans

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
    from vllm.v1.worker.gpu.kv_connector import KVConnector
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    from furiosa_opt_vllm.checkpoint import Location
    from furiosa_opt_vllm.decoder import Decoder
    from furiosa_opt_vllm.runner import Runner
else:
    CachedRequestState = FullAttentionSpec = KVConnector = Runner = SchedulerOutput = (
        SlidingWindowSpec
    ) = object


class _RequestFeature(Protocol):
    identifier: str
    mm_position: object


@final
class Placeholder:
    offset = 2
    length = 5
    _embeds = (False, True, False, True, True)

    def get_num_embeds(self) -> int:
        return sum(self._embeds)

    def extract_embeds_range(self) -> list[tuple[int, int]]:
        return [(3, 3), (5, 6)]

    def get_embeds_indices_in_range(self, start: int, stop: int) -> tuple[int, int]:
        return sum(self._embeds[:start]), sum(self._embeds[:stop])


def request(modality: str) -> CachedRequestState:
    fake = SimpleNamespace(
        mm_features=[
            SimpleNamespace(
                modality=modality,
                identifier=f"{modality}-hash",
                mm_position=Placeholder(),
            )
        ]
    )
    return cast(CachedRequestState, cast(object, fake))


def gemma_cache_runner(cache: SimpleNamespace) -> Runner:
    from furiosa_opt_vllm.decoder import Decoder

    decoder = Decoder(
        model=cast(
            engine.Decoder,
            cast(object, SimpleNamespace(cache=cache, kv_cache="bfloat16")),
        ),
        weights=cast(engine.Weights, None),
        copy=None,
        checkpoint=cast("Location", None),
        device=cast(engine.Device, None),
        vocabulary=0,
    )

    def get_num_kv_heads(_config: object) -> int:
        return 8

    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            text_config=SimpleNamespace(
                num_key_value_heads=8,
                head_dim=256,
                num_global_key_value_heads=1,
                global_head_dim=512,
            )
        ),
        parallel_config=object(),
        get_num_kv_heads=get_num_kv_heads,
        # vLLM's model-wide geometry uses the largest head across heterogeneous layers.
        get_head_size=lambda: 512,
    )

    runner = cast(
        Runner,
        cast(
            object,
            SimpleNamespace(
                model=decoder,
                vllm_config=SimpleNamespace(
                    model_config=config, parallel_config=config.parallel_config
                ),
            ),
        ),
    )
    return runner


def test_vllm_describes_interleaved_gemma4_cache_groups() -> None:
    from furiosa_opt_vllm.paging import describe, physical_spec

    sliding = SimpleNamespace(block=16, bytes=16 * 2 * 8 * 256 * 2)
    full = SimpleNamespace(block=16, bytes=16 * 2 * 1 * 512 * 2)
    cache = SimpleNamespace(
        pools=(sliding, full),
        groups=(
            SimpleNamespace(pool=0, window=256, layers=[0, 2], kind=engine.decoder.Kind.Paged()),
            SimpleNamespace(pool=1, window=None, layers=[1], kind=engine.decoder.Kind.Paged()),
        ),
    )
    specs = describe(gemma_cache_runner(cache))
    sliding_spec = cast(SlidingWindowSpec, specs["layers.0"])
    full_spec = cast(FullAttentionSpec, specs["layers.1"])

    assert set(specs) == {"layers.0", "layers.1", "layers.2"}
    assert sliding_spec.page_size_bytes == sliding.bytes
    assert sliding_spec.sliding_window == 256
    assert sliding_spec.num_kv_heads == 8
    assert sliding_spec.head_size == 256
    assert physical_spec(full_spec).page_size_bytes == full.bytes
    assert full_spec.page_size_bytes == sliding.bytes
    assert full_spec.block_size == full.block
    assert full_spec.num_kv_heads == 1
    assert full_spec.head_size == 512
    assert specs["layers.2"] == specs["layers.0"]


def test_gemma4_scheduler_groups_keep_native_tables_and_physical_pages() -> None:
    from vllm.v1.core.kv_cache_utils import get_kv_cache_groups
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from furiosa_opt_vllm.cache import assigned
    from furiosa_opt_vllm.paging import describe, physical_spec

    pools = (SimpleNamespace(block=16, bytes=131072), SimpleNamespace(block=16, bytes=32768))
    cache = SimpleNamespace(
        pools=pools,
        groups=tuple(
            SimpleNamespace(
                pool=int(group == 5),
                window=None if group == 5 else 1024,
                layers=list(range(group, 48, 6)),
                kind=engine.decoder.Kind.Paged(),
            )
            for group in range(6)
        ),
    )
    specs = describe(gemma_cache_runner(cache))
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC),
        speculative_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(
            model_type="gemma4_unified", hf_config=SimpleNamespace(model_type="gemma4_unified")
        ),
    )
    groups = get_kv_cache_groups(config, specs)

    assert [group.layer_names for group in groups] == [
        [f"layers.{i}" for i in range(group, 48, 6)] for group in range(6)
    ]
    for group in groups:
        for name in group.layer_names:
            actual = physical_spec(assigned(group, name))
            full_layer = int(name.rsplit(".", 1)[1]) % 6 == 5
            assert actual.page_size_bytes == (32768 if full_layer else 131072)
            assert actual.head_size == (512 if full_layer else 256)
            assert actual.num_kv_heads == (1 if full_layer else 8)
            assert actual.block_size == 16


@pytest.mark.parametrize("memory", [600 * 1024**2, 2**40])
def test_shared_scheduler_pool_keeps_native_dense_cache_within_memory_and_i32(memory: int) -> None:
    from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups, get_kv_cache_groups
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from furiosa_opt_vllm.decoder import Decoder
    from furiosa_opt_vllm.paging import available, describe

    cache = SimpleNamespace(
        pools=(SimpleNamespace(block=16, bytes=131072), SimpleNamespace(block=16, bytes=32768)),
        groups=tuple(
            SimpleNamespace(
                pool=int(group == 5),
                window=None if group == 5 else 1024,
                layers=list(range(group, 48, 6)),
                kind=engine.decoder.Kind.Paged(),
            )
            for group in range(6)
        ),
    )
    runner = gemma_cache_runner(cache)
    fixture = cast(SimpleNamespace, cast(object, runner))
    fixture.model = replace(
        cast(Decoder, runner.model),
        device=cast(
            engine.Device, cast(object, SimpleNamespace(available=memory, capacity=memory))
        ),
    )
    fixture.state = SimpleNamespace(workspace=0)
    fixture.selection = SimpleNamespace(capacity=lambda blocks: blocks)
    settings = fixture.vllm_config
    settings.cache_config = SimpleNamespace(
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
        kv_cache_memory_bytes=None,
        gpu_memory_utilization=1,
        num_gpu_blocks_override=None,
        prefix_cache_retention_interval=None,
    )
    settings.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    settings.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
    settings.attention_config = SimpleNamespace(hisparse_config=None)
    settings.speculative_config = None
    settings.model_config.model_type = "gemma4_unified"
    settings.model_config.hf_config.model_type = "gemma4_unified"
    groups = get_kv_cache_groups(settings, describe(runner))
    allocated = get_kv_cache_config_from_groups(settings, groups, available(runner))
    native_bytes_per_block = sum(
        cache.pools[group.pool].bytes * len(group.layers) for group in cache.groups
    )

    assert allocated.num_blocks * native_bytes_per_block <= memory
    assert allocated.num_blocks <= min(2**31 // pool.bytes for pool in cache.pools)


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
def test_cached_media_rows_follow_placeholder_offsets_across_prefill_chunks(
    modality: str,
) -> None:
    rows = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    state = request(modality)
    cache = {f"{modality}-hash": rows}
    actual = spans(state, cache, 4, 7)

    assert len(actual) == 1
    assert actual[0].offset == 1
    assert torch.equal(actual[0].rows, rows[1:3])
    index = vars(state)["_furiosa_opt_media_index"]
    assert spans(state, cache, 0, 2) == []
    assert vars(state)["_furiosa_opt_media_index"] is index


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
def test_missing_cached_media_rows_fail_only_when_the_chunk_uses_them(modality: str) -> None:
    with pytest.raises(RuntimeError) as error:
        spans(request(modality), {}, 5, 6)

    assert str(error.value) == f"{modality} encoder rows for {modality}-hash are not cached"

    assert spans(request(modality), {}, 0, 2) == []
    # A Gemma placeholder can contain ordinary marker tokens between embedded media rows.
    assert spans(request(modality), {}, 2, 3) == []


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (torch.ones(3, dtype=torch.bfloat16), "encoder cache must hold nonempty rank-2 BF16 rows"),
        (
            torch.ones((3, 4), dtype=torch.float32),
            "encoder cache must hold nonempty rank-2 BF16 rows",
        ),
        (
            torch.ones((2, 4), dtype=torch.bfloat16),
            "cached media source has 2 rows for 3 placeholder positions",
        ),
    ],
)
def test_malformed_cached_media_rows_are_rejected(rows: torch.Tensor, message: str) -> None:
    state = request("image")

    with pytest.raises(ValueError) as error:
        spans(state, {"image-hash": rows}, 3, 7)

    assert str(error.value) == message


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_media_error_finishes_connector_and_preserves_forward_error(
    monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool
) -> None:
    from furiosa_opt_vllm import model_runner
    from furiosa_opt_vllm.decoder import Decoder

    forward_error = ValueError("malformed cached media rows")
    cleanup_error = RuntimeError("connector cleanup failed")

    @final
    class Connector:
        finished = 0
        active = False

        def pre_forward(self, _scheduler: object) -> None:
            if self.active:
                raise RuntimeError("previous connector step is still active")
            self.active = True

        def finish_forward(self) -> None:
            self.finished += 1
            self.active = False
            if cleanup_fails:
                raise cleanup_error

        def post_forward(self, _finished_req_ids: set[str]) -> None:
            return None

    runner = object.__new__(model_runner.FuriosaModelRunner)
    runner.model = object.__new__(Decoder)
    runner.pending = None
    runner.encoder_cache = {}
    connector = Connector()
    runner.kv_connector = cast(KVConnector, cast(object, connector))
    model_request = vars(model_runner)["request"]
    model_sequence = vars(model_runner)["sequence"]

    def update_request(*_args: object) -> None:
        return None

    monkeypatch.setattr(model_request, "update", update_request)
    monkeypatch.setattr(
        model_runner.ECConnectorModelRunnerMixin,
        "maybe_get_ec_connector_output",
        staticmethod(lambda *_args, **_kwargs: nullcontext(None)),
    )

    def fail_forward(*_args: object) -> object:
        raise forward_error

    monkeypatch.setattr(model_sequence, "forward", fail_forward)
    scheduler = cast(
        SchedulerOutput,
        cast(
            object,
            SimpleNamespace(num_scheduled_tokens={"request": 1}, finished_req_ids=set()),
        ),
    )

    with pytest.raises(ValueError) as error:
        runner.execute_model(scheduler)

    assert error.value is forward_error
    assert connector.finished == 1
    assert (error.value.__cause__ is cleanup_error) is cleanup_fails
    if not cleanup_fails:

        def successful_forward(*_args: object) -> None:
            return None

        monkeypatch.setattr(model_sequence, "forward", successful_forward)

        assert runner.execute_model(scheduler) is None
        assert connector.finished == 2
        assert not connector.active


def test_unsupported_vllm_modality_is_rejected() -> None:
    with pytest.raises(NotImplementedError, match="Gemma 4 consumes no text encoder rows"):
        spans(request("text"), {}, 0, 8)


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
@pytest.mark.parametrize(
    ("cache_mode", "request_count"),
    [
        ("cache-hit", 1),
        ("cache-hit", 2),
        ("cache-miss", 1),
        ("cache-miss", 2),
        ("mixed", 2),
    ],
    ids=["hit-one", "hit-two", "miss-one", "miss-two", "mixed-two"],
)
def test_paged_request_consumes_framework_encoder_rows(
    monkeypatch: pytest.MonkeyPatch, modality: str, cache_mode: str, request_count: int
) -> None:
    @final
    class Request:
        rows: Sequence[Sequence[int]]
        overrides: list[engine.decoder.EmbeddingOverride]

        def __init__(self, rows: Sequence[Sequence[int]], *_args: object, **kwargs: object) -> None:
            self.rows = rows
            self.overrides = cast(list[engine.decoder.EmbeddingOverride], kwargs["overrides"])

    @final
    class DeviceRows:
        def __init__(self, rows: torch.Tensor) -> None:
            self.rows = rows

        def __getitem__(self, index: slice) -> DeviceRows:
            return DeviceRows(self.rows[index])

    uploaded: list[torch.Tensor] = []
    hbm_uploads: list[DeviceRows] = []

    @final
    class HostTensor:
        @classmethod
        def from_dlpack(cls, rows: torch.Tensor) -> HostTensor:
            assert rows.device.type == "cpu"
            uploaded.append(rows)
            return cls(rows)

        def __init__(self, rows: torch.Tensor) -> None:
            self.rows = rows

        def to_hbm(self, device: object) -> DeviceRows:
            assert device is decoder.device
            rows = DeviceRows(self.rows)
            hbm_uploads.append(rows)
            return rows

    class DeviceOverride(Protocol):
        offset: int
        base: DeviceRows
        source_start: int
        row_count: int
        rows: DeviceRows

    class PackedOverride:
        def __init__(
            self, offset: int, base: DeviceRows, source_start: int, row_count: int
        ) -> None:
            self.offset = offset
            self.base = base
            self.source_start = source_start
            self.row_count = row_count
            self.rows = base[source_start : source_start + row_count]

        @classmethod
        def packed(
            cls, offset: int, base: DeviceRows, source_start: int, row_count: int
        ) -> PackedOverride:
            return cls(offset, base, source_start, row_count)

    paged_engine = vars(paged)["engine"]
    monkeypatch.setattr(paged_engine.decoder, "Request", Request)
    monkeypatch.setattr(paged_engine.decoder, "EmbeddingOverride", PackedOverride, raising=False)
    monkeypatch.setattr(paged_engine, "HostTensor", HostTensor)

    def with_media(
        offset: int, identifier: str, block_ids: tuple[list[int], ...]
    ) -> CachedRequestState:
        state = request(modality)
        state.block_ids = block_ids
        feature = cast(_RequestFeature, cast(object, state.mm_features[0]))
        feature.identifier = identifier

        def embed_range() -> list[tuple[int, int]]:
            return [(offset, offset)]

        def get_embed_indices(start: int, stop: int) -> tuple[int, int]:
            return start, stop

        feature.mm_position = SimpleNamespace(
            offset=offset,
            length=1,
            get_num_embeds=lambda: 1,
            extract_embeds_range=embed_range,
            get_embeds_indices_in_range=get_embed_indices,
        )
        return state

    first_id = f"{modality}-first"
    first_state = with_media(0, first_id, ([4], [19]))
    requests = {"request-1": first_state}
    scheduled_rows: list[Row[str]] = [Row("request-1", 0, True)]
    rows: dict[str, torch.Tensor] = {}
    if cache_mode != "cache-miss":
        rows[first_id] = torch.arange(4, dtype=torch.bfloat16).reshape(1, 4)
    second_id = f"{modality}-second"
    if request_count == 2:
        requests["request-2"] = with_media(1, second_id, ([5], [20]))
        scheduled_rows.extend((Row("request-2", 0, False), Row("request-2", 1, True)))
        if cache_mode == "cache-hit":
            rows[second_id] = torch.arange(4, 8, dtype=torch.bfloat16).reshape(1, 4)

    decoder = SimpleNamespace(
        device=object(),
        weights=object(),
        model=SimpleNamespace(cache=SimpleNamespace(groups=[1, 2])),
    )
    runner = SimpleNamespace(
        cache=object(),
        state=decoder,
        requests=requests,
        encoder_cache=rows,
        adapters=None,
    )
    call: Call[str] = Call.plan(scheduled_rows, every=True)

    class Tensor:
        def __getitem__(self, index: slice) -> Tensor:
            return self

    tokens = cast(engine.HbmTensor, cast(object, Tensor()))
    feed = paged.Feed(tokens, {}, True, {})
    submitted: list[Request] = []

    def entry(
        _weights: engine.Weights,
        _cache: engine.decoder.Cache,
        requests: list[engine.decoder.Request],
        _adapters: list[engine.decoder.Adapter | None] | None,
    ) -> engine.HbmTensor:
        submitted.extend(cast(list[Request], cast(object, requests)))
        return cast(engine.HbmTensor, object())

    decoder.model.forward = entry
    native_decoder = cast("Decoder", cast(object, decoder))
    if cache_mode != "cache-hit":
        missing_id = first_id if cache_mode == "cache-miss" else second_id
        with pytest.raises(RuntimeError) as error:
            paged.forward(cast(Runner, cast(object, runner)), native_decoder, call, feed)

        assert str(error.value) == f"{modality} encoder rows for {missing_id} are not cached"
        assert submitted == []
        assert uploaded == []
        assert hbm_uploads == []
        return

    paged.forward(cast(Runner, cast(object, runner)), native_decoder, call, feed)

    assert len(submitted) == request_count
    assert submitted[0].rows == ([4], [19])
    if request_count == 2:
        assert submitted[1].rows == ([5], [20])
    assert all(len(item.overrides) == 1 for item in submitted)
    first_override = cast(DeviceOverride, cast(object, submitted[0].overrides[0]))
    assert first_override.offset == 0
    assert first_override.base is hbm_uploads[0]
    assert first_override.source_start == 0
    assert first_override.row_count == 1
    assert torch.equal(first_override.rows.rows, rows[first_id])
    if request_count == 2:
        second_override = cast(DeviceOverride, cast(object, submitted[1].overrides[0]))
        assert second_override.offset == 1
        assert second_override.base is first_override.base
        assert second_override.source_start == 1
        assert second_override.row_count == 1
        assert torch.equal(second_override.rows.rows, rows[second_id])
    assert len(uploaded) == len(hbm_uploads) == 1
    expected_upload = [rows[first_id]]
    if request_count == 2:
        expected_upload.append(rows[second_id])
    assert torch.equal(uploaded[0], torch.cat(expected_upload))
    uploaded_rows = hbm_uploads[0].rows
    storage_pointer = uploaded_rows.untyped_storage().data_ptr()
    assert first_override.rows.rows.untyped_storage().data_ptr() == storage_pointer
    assert first_override.rows.rows.storage_offset() == uploaded_rows.storage_offset()
    if request_count == 2:
        assert second_override.rows.rows.untyped_storage().data_ptr() == storage_pointer
        assert second_override.rows.rows.storage_offset() == (
            uploaded_rows.storage_offset() + rows[first_id].numel()
        )
