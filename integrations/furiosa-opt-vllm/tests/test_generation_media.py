from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import furiosa_opt_engine as engine
from furiosa_opt_vllm.batch import Call, Row
from furiosa_opt_vllm.generation import paged
from furiosa_opt_vllm.generation.media import spans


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


def request(modality: str) -> SimpleNamespace:
    return SimpleNamespace(
        mm_features=[
            SimpleNamespace(
                modality=modality,
                identifier=f"{modality}-hash",
                mm_position=Placeholder(),
            )
        ]
    )


def test_vllm_describes_interleaved_gemma4_cache_groups() -> None:
    from furiosa_opt_vllm.decoder import Decoder
    from furiosa_opt_vllm.paging import describe

    sliding = SimpleNamespace(block=16, bytes=16 * 2 * 8 * 256 * 2)
    full = SimpleNamespace(block=16, bytes=16 * 2 * 1 * 512 * 2)
    cache = SimpleNamespace(
        pools=(sliding, full),
        groups=(
            SimpleNamespace(pool=0, window=256, layers=[0, 2], kind=engine.decoder.Kind.Paged()),
            SimpleNamespace(pool=1, window=None, layers=[1], kind=engine.decoder.Kind.Paged()),
        ),
    )
    decoder = Decoder(SimpleNamespace(cache=cache, kv_cache="bfloat16"), None, None, None, None, 32)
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
        get_num_kv_heads=lambda _: 8,
        get_head_size=lambda: 256,
    )

    specs = describe(
        SimpleNamespace(model=decoder, vllm_config=SimpleNamespace(model_config=config))
    )

    assert set(specs) == {"layers.0", "layers.1", "layers.2"}
    assert specs["layers.0"].page_size_bytes == sliding.bytes
    assert specs["layers.0"].sliding_window == 256
    assert specs["layers.0"].num_kv_heads == 8
    assert specs["layers.0"].head_size == 256
    assert specs["layers.1"].page_size_bytes == full.bytes
    assert specs["layers.1"].num_kv_heads == 1
    assert specs["layers.1"].head_size == 512
    assert specs["layers.2"] == specs["layers.0"]


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
def test_cached_media_rows_follow_placeholder_offsets_across_prefill_chunks(
    modality: str,
) -> None:
    rows = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    state = request(modality)
    cache = {f"{modality}-hash": rows}
    actual = spans(state, cache, 4, 7)

    assert len(actual) == 1
    offset, values = actual[0]
    assert offset == 1
    assert torch.equal(values, rows[1:3])
    index = state._furiosa_opt_media_index
    assert spans(state, cache, 0, 2) == []
    assert state._furiosa_opt_media_index is index


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
def test_missing_cached_media_rows_fail_only_when_the_chunk_uses_them(modality: str) -> None:
    with pytest.raises(RuntimeError, match=f"{modality} encoder rows.*not cached"):
        spans(request(modality), {}, 5, 6)

    assert spans(request(modality), {}, 0, 2) == []
    # A Gemma placeholder can contain ordinary marker tokens between embedded media rows.
    assert spans(request(modality), {}, 2, 3) == []


def test_unsupported_vllm_modality_is_rejected() -> None:
    with pytest.raises(NotImplementedError, match="Gemma 4 consumes no text encoder rows"):
        spans(request("text"), {}, 0, 8)


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
@pytest.mark.parametrize("cached", [True, False], ids=["cache-hit", "cache-miss"])
def test_paged_request_consumes_framework_encoder_rows(
    monkeypatch: pytest.MonkeyPatch, modality: str, cached: bool
) -> None:
    class Request:
        def __init__(self, rows: list[list[int]], *args: object, **kwargs: object) -> None:
            self.rows = rows
            self.overrides = kwargs["overrides"]

    class DeviceRows:
        def __init__(self, rows: torch.Tensor) -> None:
            self.rows = rows

    class HostTensor:
        @classmethod
        def from_dlpack(cls, rows: torch.Tensor) -> HostTensor:
            assert rows.device.type == "cpu"
            return cls(rows)

        def __init__(self, rows: torch.Tensor) -> None:
            self.rows = rows

        def to_hbm(self, device: object) -> DeviceRows:
            assert device is decoder.device
            return DeviceRows(self.rows)

    monkeypatch.setattr(paged.engine.decoder, "Request", Request)
    monkeypatch.setattr(
        paged.engine.decoder,
        "EmbeddingOverride",
        lambda offset, rows: SimpleNamespace(offset=offset, rows=rows),
        raising=False,
    )
    monkeypatch.setattr(paged.engine, "HostTensor", HostTensor)
    request_state = request(modality)
    request_state.block_ids = ([4], [19])
    request_state.mm_features[0].mm_position = SimpleNamespace(
        offset=0,
        length=1,
        get_num_embeds=lambda: 1,
        extract_embeds_range=lambda: [(0, 0)],
        get_embeds_indices_in_range=lambda start, stop: (start, stop),
    )
    rows = torch.arange(4, dtype=torch.bfloat16).reshape(1, 4)
    decoder = SimpleNamespace(
        device=object(), model=SimpleNamespace(cache=SimpleNamespace(groups=[1, 2]))
    )
    runner = SimpleNamespace(
        cache=object(),
        state=decoder,
        requests={"request": request_state},
        encoder_cache={f"{modality}-hash": rows} if cached else {},
        adapters=None,
    )
    call = Call.plan([Row("request", 0, True)], every=True)

    class Tensor:
        def __getitem__(self, index: slice) -> Tensor:
            return self

    tokens = Tensor()
    feed = paged.Feed(tokens, {}, True, {})
    submitted: list[Request] = []

    def entry(requests: list[Request], cache: object, adapters: object) -> object:
        submitted.extend(requests)
        return object()

    if not cached:
        with pytest.raises(RuntimeError, match=f"{modality} encoder rows.*not cached"):
            paged.forward(runner, entry, call, feed)
        assert submitted == []
        return

    paged.forward(runner, entry, call, feed)

    assert len(submitted) == 1
    assert submitted[0].rows == ([4], [19])
    assert len(submitted[0].overrides) == 1
    replacement = submitted[0].overrides[0]
    assert replacement.offset == 0
    assert torch.equal(replacement.rows.rows, rows)
