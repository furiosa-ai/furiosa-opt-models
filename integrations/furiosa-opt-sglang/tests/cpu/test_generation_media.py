from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast, final

import numpy as np
import pytest
import torch

import furiosa_opt_engine as engine
from furiosa_opt_engine.media import (
    MediaRows,
    MediaSource,
    MediaSpan,
    MediaSpanIndex,
    cached_rows,
    upload_overrides,
)
from furiosa_opt_sglang.batch import Batch
from furiosa_opt_sglang.decoder import Decoder
from furiosa_opt_sglang.generation import sequence
from furiosa_opt_sglang.generation.gemma4_media import spans
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


class Modality(Enum):
    IMAGE = auto()
    VIDEO = auto()
    AUDIO = auto()


@dataclass(slots=True)
class Source:
    modality: str
    rows: int


def test_shared_media_span_index_selects_only_intersections() -> None:
    index = MediaSpanIndex(
        [
            MediaSpan(start=7, stop=10, source_start=8, value="audio"),
            MediaSpan(start=2, stop=4, source_start=5, value="image"),
        ]
    )

    assert index.intersect(0, 2) == ()
    assert index.intersect(3, 3) == ()
    assert index.intersect(3, 8) == (
        MediaSpan(start=3, stop=4, source_start=6, value="image"),
        MediaSpan(start=7, stop=8, source_start=8, value="audio"),
    )
    assert index.intersect(4, 7) == ()
    with pytest.raises(ValueError, match="media prompt spans overlap"):
        MediaSpanIndex(
            [
                MediaSpan(start=2, stop=5, source_start=0, value="image"),
                MediaSpan(start=4, stop=7, source_start=0, value="video"),
            ]
        )
    source = Source(modality="video", rows=4)
    with pytest.raises(ValueError) as error:
        MediaSpanIndex(
            [
                MediaSpan(start=2, stop=4, source_start=5, value=source),
                MediaSpan(start=7, stop=9, source_start=6, value=source),
            ]
        )
    assert str(error.value) == "media source spans overlap or are out of order"
    with pytest.raises(ValueError) as error:
        MediaSpanIndex(
            [
                MediaSpan(start=2, stop=4, source_start=5, value=source),
                MediaSpan(start=7, stop=9, source_start=0, value=source),
            ]
        )
    assert str(error.value) == "media source spans overlap or are out of order"
    with pytest.raises(ValueError, match="media spans must be nonempty"):
        MediaSpan(start=3, stop=3, source_start=0, value="empty")
    with pytest.raises(ValueError) as error:
        MediaSpan(start=-1, stop=1, source_start=0, value="negative prompt")
    assert str(error.value) == "media spans must be nonempty and start at a prompt row"
    with pytest.raises(ValueError) as error:
        MediaSpan(start=1, stop=2, source_start=-1, value="negative source")
    assert str(error.value) == "media source rows must start at a nonnegative row"
    with pytest.raises(ValueError, match="media span bounds must be integers"):
        MediaSpan(start=True, stop=4, source_start=0, value="bool")
    with pytest.raises(ValueError, match="media span bounds must be integers"):
        MediaSpan(start=2, stop=cast(int, 4.5), source_start=0, value="float")
    with pytest.raises(ValueError, match="prompt chunk bounds must be integers"):
        index.intersect(3, cast(int, 4.5))
    with pytest.raises(ValueError, match="prompt chunk bounds must be integers"):
        index.intersect(True, 4)
    with pytest.raises(ValueError) as error:
        index.intersect(-1, 1)
    assert str(error.value) == "prompt chunk is not an ordered nonnegative row range"
    with pytest.raises(ValueError) as error:
        index.intersect(4, 3)
    assert str(error.value) == "prompt chunk is not an ordered nonnegative row range"


def test_media_rows_accept_nonempty_rank2_bf16() -> None:
    rows = torch.ones((1, 4), dtype=torch.bfloat16)
    assert MediaRows(offset=0, rows=rows).rows is rows
    assert MediaRows(offset=2, rows=rows).offset == 2


def test_media_rows_reject_noninteger_offset() -> None:
    with pytest.raises(ValueError) as error:
        MediaRows(offset=cast(int, 1.5), rows=torch.ones((1, 4), dtype=torch.bfloat16))

    assert str(error.value) == "media request offset must be an integer"


def test_media_rows_reject_negative_offset() -> None:
    with pytest.raises(ValueError) as error:
        MediaRows(offset=-1, rows=torch.ones((1, 4), dtype=torch.bfloat16))

    assert str(error.value) == "media request offset must be nonnegative"


@pytest.mark.parametrize(
    "rows",
    [
        object(),
        torch.ones((4,), dtype=torch.bfloat16),
        torch.ones((1, 4), dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.bfloat16),
        torch.empty((1, 0), dtype=torch.bfloat16),
    ],
    ids=["not-tensor", "wrong-rank", "wrong-dtype", "no-rows", "no-columns"],
)
def test_media_rows_reject_malformed_tensors(rows: object) -> None:
    with pytest.raises(ValueError) as error:
        MediaRows(offset=0, rows=cast(torch.Tensor, rows))

    assert str(error.value) == "media rows must be nonempty rank-2 BF16 tensors"


@pytest.mark.parametrize(
    "many_spans",
    [False, True],
    ids=["one-span", "many-spans"],
)
def test_shared_media_selection_and_upload_is_one_transfer_with_row_aliases(
    monkeypatch: pytest.MonkeyPatch, many_spans: bool
) -> None:
    uploads: list[torch.Tensor] = []
    source = Source(modality="image", rows=4 if many_spans else 2)
    rows = torch.arange(source.rows * 4, dtype=torch.bfloat16).reshape(source.rows, 4)
    indexed: list[MediaSpan[MediaSource]] = [
        MediaSpan[MediaSource](start=2, stop=4, source_start=0, value=source)
    ]
    if many_spans:
        indexed.append(MediaSpan[MediaSource](start=7, stop=9, source_start=2, value=source))
    index: MediaSpanIndex[MediaSource] = MediaSpanIndex(indexed)

    def resolve(_source: MediaSource) -> object:
        return rows

    selected = cached_rows(index, 3, 9 if many_spans else 4, resolve)
    expected_offsets = [0, 4] if many_spans else [0]
    expected_rows = [rows[1:2], rows[2:4]] if many_spans else [rows[1:2]]
    groups = [selected, [MediaRows(offset=1, rows=rows[:1])]]

    @final
    class DeviceRows:
        rows: torch.Tensor

        def __init__(self, rows: torch.Tensor) -> None:
            self.rows = rows

        def __getitem__(self, index: slice) -> DeviceRows:
            return DeviceRows(self.rows[index])

    @final
    class HostTensor:
        rows: torch.Tensor

        def __init__(self, rows: torch.Tensor) -> None:
            self.rows = rows

        @classmethod
        def from_dlpack(cls, rows: torch.Tensor) -> HostTensor:
            return cls(rows)

        def to_hbm(self, device: object) -> DeviceRows:
            assert device is target_device
            uploads.append(self.rows)
            return DeviceRows(self.rows)

    @final
    class EmbeddingOverride:
        offset: int
        base: DeviceRows
        source_start: int
        row_count: int
        rows: DeviceRows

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
        ) -> EmbeddingOverride:
            return cls(offset, base, source_start, row_count)

    target_device = cast(engine.Device, object())
    monkeypatch.setattr(engine, "HostTensor", HostTensor)
    monkeypatch.setattr(engine.decoder, "EmbeddingOverride", EmbeddingOverride, raising=False)

    actual = upload_overrides(target_device, groups)

    assert len(uploads) == 1
    assert [override.offset for override in actual[0]] == expected_offsets
    assert [override.offset for override in actual[1]] == [1]
    assert torch.equal(uploads[0], torch.cat([*expected_rows, rows[:1]]))
    packed_base = actual[0][0].base
    assert all(override.base is packed_base for group in actual for override in group)
    assert [override.source_start for override in actual[0]] == [0, 1][: len(expected_rows)]
    assert [override.row_count for override in actual[0]] == [1, 2][: len(expected_rows)]
    assert actual[1][0].source_start == sum(value.shape[0] for value in expected_rows)
    assert actual[1][0].row_count == 1
    for override, expected in zip(actual[0], expected_rows, strict=True):
        assert torch.equal(cast(DeviceRows, cast(object, override.rows)).rows, expected)
    assert torch.equal(cast(DeviceRows, cast(object, actual[1][0].rows)).rows, rows[:1])


def request(rows: torch.Tensor | None, modality: Modality = Modality.VIDEO) -> SimpleNamespace:
    item = SimpleNamespace(
        modality=modality,
        offsets=[(3, 4), (7, 8)],
        precomputed_embeddings=rows,
    )
    return SimpleNamespace(multimodal_inputs=SimpleNamespace(mm_items=[item]))


def test_media_span_cannot_select_rows_past_the_encoder_source() -> None:
    source = Source(modality="image", rows=4)
    index: MediaSpanIndex[MediaSource] = MediaSpanIndex(
        [MediaSpan[MediaSource](start=2, stop=5, source_start=3, value=source)]
    )
    rows = torch.ones((4, 2), dtype=torch.bfloat16)

    with pytest.raises(ValueError) as error:
        cached_rows(index, 2, 5, lambda _source: rows)

    assert str(error.value) == "cached media source rows [3, 6) exceed its declared 4 rows"


@pytest.mark.parametrize("modality", list(Modality))
def test_cached_media_rows_follow_offsets_across_prefill_chunks(modality: Modality) -> None:
    rows = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    state = request(rows, modality)
    actual = spans(state, 4, 8)

    assert [(item.offset, item.rows.shape[0]) for item in actual] == [(0, 1), (3, 1)]
    assert torch.equal(actual[0].rows, rows[1:2])
    assert torch.equal(actual[1].rows, rows[2:3])
    index = state._furiosa_opt_media_index
    assert spans(state, 0, 3) == []
    assert state._furiosa_opt_media_index is index


@pytest.mark.parametrize("modality", list(Modality))
def test_inline_encoder_rows_are_loaded_once_and_reused(modality: Modality) -> None:
    rows = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    state = request(None, modality)
    encoded = []

    def encode(item: object, kind: str) -> object:
        encoded.append((item, kind))
        return rows

    assert spans(state, 0, 3, encode) == []
    assert encoded == []
    first = spans(state, 3, 5, encode)
    second = spans(state, 7, 9, encode)

    assert len(encoded) == 1
    assert encoded[0][1] == modality.name.lower()
    assert torch.equal(first[0].rows, rows[:2])
    assert torch.equal(second[0].rows, rows[2:])
    assert state.multimodal_inputs.mm_items[0].precomputed_embeddings is rows


@pytest.mark.parametrize("modality", list(Modality))
def test_missing_cached_media_rows_fail_only_for_intersecting_rows(modality: Modality) -> None:
    with pytest.raises(RuntimeError, match=f"{modality.name.lower()} encoder rows are not cached"):
        spans(request(None, modality), 7, 8)

    assert spans(request(None, modality), 0, 3) == []


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (torch.ones(4, dtype=torch.bfloat16), "encoder cache must hold nonempty rank-2 BF16 rows"),
        (
            torch.ones((4, 4), dtype=torch.float32),
            "encoder cache must hold nonempty rank-2 BF16 rows",
        ),
        (
            torch.ones((3, 4), dtype=torch.bfloat16),
            "cached media source has 3 rows for 4 placeholder positions",
        ),
    ],
)
def test_malformed_cached_media_rows_are_rejected(rows: torch.Tensor, message: str) -> None:
    state = request(rows)

    with pytest.raises(ValueError) as error:
        spans(state, 3, 9)

    assert str(error.value) == message


def test_unsupported_sglang_modality_is_rejected() -> None:
    state = request(None, Modality.IMAGE)
    state.multimodal_inputs.mm_items[0].modality = SimpleNamespace(name="TEXT")

    with pytest.raises(NotImplementedError, match="Gemma 4 consumes no text encoder rows"):
        spans(state, 0, 8)


@pytest.mark.parametrize("modality", list(Modality))
@pytest.mark.parametrize(
    ("cache_mode", "request_count"),
    [("cache-hit", 1), ("cache-hit", 2), ("cache-miss", 1), ("cache-miss", 2), ("mixed", 2)],
    ids=["hit-one", "hit-two", "miss-one", "miss-two", "mixed-two"],
)
def test_paged_request_consumes_framework_encoder_rows(
    monkeypatch: pytest.MonkeyPatch, modality: Modality, cache_mode: str, request_count: int
) -> None:
    submitted: list[Request] = []
    uploads: list[object] = []

    @final
    class Request:
        rows: list[list[int]]
        overrides: object

        def __init__(self, rows: list[list[int]], *args: object, **kwargs: object) -> None:
            self.rows = rows
            self.overrides = kwargs["overrides"]

    @final
    class Tensor:
        rows: np.ndarray | torch.Tensor

        def __init__(self, rows: np.ndarray | torch.Tensor) -> None:
            self.rows = rows

        def __getitem__(self, index: slice) -> Tensor:
            return Tensor(self.rows[index])

    @final
    class HostTensor:
        rows: np.ndarray | torch.Tensor

        @classmethod
        def from_dlpack(cls, rows: object) -> HostTensor:
            if isinstance(rows, torch.Tensor):
                assert rows.device.type == "cpu"
                return cls(rows)
            assert isinstance(rows, np.ndarray)
            return cls(rows)

        def __init__(self, rows: np.ndarray | torch.Tensor) -> None:
            self.rows = rows

        def to_hbm(self, device: object) -> Tensor:
            assert device is decoder.device
            uploads.append(self.rows)
            return Tensor(self.rows)

    @final
    class Replacement:
        offset: int
        base: Tensor
        source_start: int
        row_count: int
        rows: Tensor

        def __init__(self, offset: int, base: Tensor, source_start: int, row_count: int) -> None:
            self.offset = offset
            self.base = base
            self.source_start = source_start
            self.row_count = row_count
            self.rows = base[source_start : source_start + row_count]

        @classmethod
        def packed(
            cls, offset: int, base: Tensor, source_start: int, row_count: int
        ) -> Replacement:
            return cls(offset, base, source_start, row_count)

    monkeypatch.setattr(engine.decoder, "Request", Request)
    monkeypatch.setattr(engine.decoder, "EmbeddingOverride", Replacement, raising=False)
    monkeypatch.setattr(engine, "HostTensor", HostTensor)

    weights = object()

    class Loaded:
        def forward(
            self, loaded_weights: object, _storage: object, requests: list[Request]
        ) -> object:
            assert loaded_weights is weights
            submitted.extend(requests)
            return object()

    decoder = SimpleNamespace(
        model=Loaded(),
        weights=weights,
        device=object(),
        rows=8,
        vocabulary=32,
        pool=SimpleNamespace(block=16),
        cache_spec=SimpleNamespace(groups=(object(), object())),
    )

    def unavailable_encoder(_item: object, kind: str) -> object:
        raise RuntimeError(f"{kind} encoder rows are not cached")

    model = SimpleNamespace(
        cache=SimpleNamespace(storage=object()), encode_media=unavailable_encoder
    )
    positions = (0,) if request_count == 1 else (1, 4)
    token_rows = ((5,),) if request_count == 1 else ((5, 6), (7, 8))
    request_rows = [
        torch.full((1, 4), index + 1, dtype=torch.bfloat16)
        if cache_mode == "cache-hit" or (cache_mode == "mixed" and index == 0)
        else None
        for index in range(request_count)
    ]
    requests = []
    for index, rows in enumerate(request_rows):
        request_state = request(rows, modality)
        media_position = positions[index] + (1 if request_count == 2 and index == 0 else 0)
        request_state.multimodal_inputs.mm_items[0].offsets = [(media_position, media_position)]
        request_state.kv = SimpleNamespace(req_pool_idx=index)
        requests.append(request_state)
    pool_rows = torch.zeros((request_count, max(positions) + len(token_rows[-1])), dtype=torch.long)
    pool = SimpleNamespace(req_to_token=pool_rows)
    batch = SimpleNamespace(reqs=requests)
    snapshot = SimpleNamespace(tokens=token_rows, cached=positions)

    if cache_mode != "cache-hit":
        message = f"{modality.name.lower()} encoder rows are not cached"
        with pytest.raises(RuntimeError, match=message):
            list(
                sequence.paged(
                    cast(Model, cast(object, model)),
                    cast(Decoder, cast(object, decoder)),
                    cast("ReqToTokenPool", cast(object, pool)),
                    cast("ScheduleBatch", cast(object, batch)),
                    cast(Batch, cast(object, snapshot)),
                    every=True,
                    feed={},
                )
            )
        assert submitted == []
        assert not any(
            isinstance(rows, torch.Tensor) and rows.dtype == torch.bfloat16 for rows in uploads
        )
        return

    list(
        sequence.paged(
            cast(Model, cast(object, model)),
            cast(Decoder, cast(object, decoder)),
            cast("ReqToTokenPool", cast(object, pool)),
            cast("ScheduleBatch", cast(object, batch)),
            cast(Batch, cast(object, snapshot)),
            every=True,
            feed={},
        )
    )

    assert len(submitted) == request_count
    assert all(request.rows == [[0], [0]] for request in submitted)
    assert all(isinstance(request.overrides, list) for request in submitted)
    overrides = [cast(list[object], request.overrides) for request in submitted]
    assert all(len(request_overrides) == 1 for request_overrides in overrides)
    media_uploads = [
        rows for rows in uploads if isinstance(rows, torch.Tensor) and rows.dtype == torch.bfloat16
    ]
    assert len(media_uploads) == 1
    assert torch.equal(media_uploads[0], torch.cat(cast(list[torch.Tensor], request_rows)))
    packed_base = cast(list[Replacement], submitted[0].overrides)[0].base
    expected_offsets = [0] if request_count == 1 else [1, 0]
    for index, (submitted_request, expected_offset) in enumerate(
        zip(submitted, expected_offsets, strict=True)
    ):
        replacement = cast(list[Replacement], submitted_request.overrides)[0]
        assert replacement.offset == expected_offset
        assert replacement.base is packed_base
        assert replacement.source_start == index
        assert replacement.row_count == 1
        assert isinstance(replacement.rows.rows, torch.Tensor)
        source_rows = request_rows[index]
        assert source_rows is not None
        assert torch.equal(replacement.rows.rows, source_rows)
