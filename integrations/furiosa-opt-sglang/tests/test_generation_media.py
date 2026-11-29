from __future__ import annotations

from enum import Enum, auto
from types import SimpleNamespace

import pytest
import torch

from furiosa_opt_engine.media import MediaSpanIndex
from furiosa_opt_sglang.generation import sequence
from furiosa_opt_sglang.generation.media import spans


class Modality(Enum):
    IMAGE = auto()
    VIDEO = auto()
    AUDIO = auto()


def test_shared_media_span_index_selects_only_intersections() -> None:
    index = MediaSpanIndex([(2, 4, 5, "image"), (7, 10, 8, "audio")])

    assert index.intersect(0, 2) == ()
    assert index.intersect(3, 8) == (
        (3, 4, 6, "image"),
        (7, 8, 8, "audio"),
    )
    assert index.intersect(4, 7) == ()
    with pytest.raises(ValueError, match="media prompt spans overlap"):
        MediaSpanIndex([(2, 5, 0, "image"), (4, 7, 0, "video")])


def request(rows: torch.Tensor | None, modality: Modality = Modality.VIDEO) -> SimpleNamespace:
    item = SimpleNamespace(
        modality=modality,
        offsets=[(3, 4), (7, 8)],
        precomputed_embeddings=rows,
    )
    return SimpleNamespace(multimodal_inputs=SimpleNamespace(mm_items=[item]))


@pytest.mark.parametrize("modality", list(Modality))
def test_cached_media_rows_follow_offsets_across_prefill_chunks(modality: Modality) -> None:
    rows = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    state = request(rows, modality)
    actual = spans(state, 4, 8)

    assert [(offset, values.shape[0]) for offset, values in actual] == [(0, 1), (3, 1)]
    assert torch.equal(actual[0][1], rows[1:2])
    assert torch.equal(actual[1][1], rows[2:3])
    index = state._furiosa_opt_media_index
    assert spans(state, 0, 3) == []
    assert state._furiosa_opt_media_index is index


@pytest.mark.parametrize("modality", list(Modality))
def test_missing_cached_media_rows_fail_only_for_intersecting_rows(modality: Modality) -> None:
    with pytest.raises(RuntimeError, match=f"{modality.name.lower()} encoder rows are not cached"):
        spans(request(None, modality), 7, 8)

    assert spans(request(None, modality), 0, 3) == []


def test_unsupported_sglang_modality_is_rejected() -> None:
    state = request(None, Modality.IMAGE)
    state.multimodal_inputs.mm_items[0].modality = SimpleNamespace(name="TEXT")

    with pytest.raises(NotImplementedError, match="Gemma 4 consumes no text encoder rows"):
        spans(state, 0, 8)


@pytest.mark.parametrize("modality", list(Modality))
@pytest.mark.parametrize("cached", [True, False], ids=["cache-hit", "cache-miss"])
def test_paged_request_consumes_framework_encoder_rows(
    monkeypatch: pytest.MonkeyPatch, modality: Modality, cached: bool
) -> None:
    submitted: list[object] = []

    class Request:
        def __init__(self, rows: list[list[int]], *args: object, **kwargs: object) -> None:
            self.rows = rows
            self.overrides = kwargs["overrides"]

    class Tensor:
        def __init__(self, rows: object) -> None:
            self.rows = rows

        def __getitem__(self, index: slice) -> Tensor:
            return self

    class HostTensor:
        @classmethod
        def from_dlpack(cls, rows: object) -> HostTensor:
            if isinstance(rows, torch.Tensor):
                assert rows.device.type == "cpu"
            return cls(rows)

        def __init__(self, rows: object) -> None:
            self.rows = rows

        def to_hbm(self, device: object) -> Tensor:
            assert device is decoder.device
            return Tensor(self.rows)

    monkeypatch.setattr(sequence.engine.decoder, "Request", Request)
    monkeypatch.setattr(
        sequence.engine.decoder,
        "EmbeddingOverride",
        lambda offset, rows: SimpleNamespace(offset=offset, rows=rows),
        raising=False,
    )
    monkeypatch.setattr(sequence.engine, "HostTensor", HostTensor)

    class Loaded:
        def forward(self, requests: list[Request], storage: object) -> object:
            submitted.extend(requests)
            return object()

    decoder = SimpleNamespace(
        model=Loaded(),
        device=object(),
        rows=8,
        vocabulary=32,
        pool=SimpleNamespace(block=16),
        cache_spec=SimpleNamespace(groups=(object(), object())),
    )
    model = SimpleNamespace(cache=SimpleNamespace(storage=object()))
    pool = SimpleNamespace(req_to_token=torch.tensor([[0, 0, 0, 0]]))
    encoder_rows = torch.ones((1, 4), dtype=torch.bfloat16) if cached else None
    request_state = request(encoder_rows, modality)
    request_state.multimodal_inputs.mm_items[0].offsets = [(0, 0)]
    request_state.kv = SimpleNamespace(req_pool_idx=0)
    batch = SimpleNamespace(reqs=[request_state])
    snapshot = SimpleNamespace(tokens=((5,),), cached=(0,))

    if not cached:
        message = f"{modality.name.lower()} encoder rows are not cached"
        with pytest.raises(RuntimeError, match=message):
            list(sequence.paged(model, decoder, pool, batch, snapshot, every=True, feed={}))
        assert submitted == []
        return

    list(sequence.paged(model, decoder, pool, batch, snapshot, every=True, feed={}))

    assert len(submitted) == 1
    assert submitted[0].rows == [[0], [0]]
    assert len(submitted[0].overrides) == 1
    assert encoder_rows is not None
    replacement = submitted[0].overrides[0]
    assert replacement.offset == 0
    assert torch.equal(replacement.rows.rows, encoder_rows)
