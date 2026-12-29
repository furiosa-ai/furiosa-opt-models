"""Draft session prefix reuse and batching, and the draft's compatibility with its target."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

# Plugin entry points load after SGLang startup; mirror that order for standalone test runs.
import sglang  # noqa: F401
from numpy.typing import NDArray

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder import draft as drafting
from furiosa_opt_sglang.decoder import step as plugin
from furiosa_opt_sglang.decoder.draft import (
    DraftRequest,
    DraftSession,
    validate_draft_decoder,
    validate_draft_vocabulary,
)
from furiosa_opt_sglang.decoder.drafter import resolve_mask_token

BLOCKS = 32
VOCABULARY = 5


class Device:
    """Copies between arrays that stand in for device buffers."""

    def copy(self, pairs: Sequence[tuple[Tensor, Tensor]]) -> None:
        for source, target in pairs:
            assert source.buffer.shape == target.buffer.shape
            target.buffer[:] = source.buffer


DEVICE = cast(engine.Device, cast(object, Device()))


@dataclass(frozen=True, slots=True)
class Tensor:
    """Host stand-in for token tensors, whose slices share its rows; it has no device or kernel
    behavior."""

    buffer: NDArray[np.int32]

    @staticmethod
    def from_dlpack(value: NDArray[np.int32]) -> Tensor:
        return Tensor(value.copy())

    @staticmethod
    def empty(shape: list[int], dtype: str, *, device: object) -> Tensor:
        assert dtype == "int32" and device is DEVICE
        # Rows no copy fills hold an ID the recorder refuses.
        return Tensor(np.full(shape, -1, dtype=np.int32))

    def to_device(self, device: object) -> Tensor:
        assert device is DEVICE
        return self

    def to_host(self, device: object) -> Tensor:
        assert device is DEVICE
        return self

    def numpy(self) -> NDArray[np.int32]:
        return self.buffer

    def __getitem__(self, rows: slice) -> Tensor:
        return Tensor(self.buffer[rows])


@dataclass(frozen=True, slots=True)
class Input:
    tokens: Tensor

    @staticmethod
    def ids(ids: Tensor) -> Input:
        return Input(ids)


@dataclass(frozen=True, slots=True)
class Seq:
    """A sequence recorded by the host stand-in decoder."""

    len: int
    past: int
    cache: list[engine.decoder.cache.Table]
    keep: engine.decoder.Keep

    @property
    def blocks(self) -> tuple[tuple[int, ...], ...]:
        """The block table of each cache."""
        tables = [
            table for table in self.cache if isinstance(table, engine.decoder.cache.Table.Paged)
        ]
        assert len(tables) == len(self.cache)
        return tuple(tuple(table.blocks) for table in tables)


@dataclass(frozen=True, slots=True)
class Metadata:
    sequences: list[Seq]

    def to_device(self, device: object) -> Metadata:
        assert device is DEVICE
        return self


@dataclass(slots=True)
class Cache:
    """Allocation metadata only; the host stand-in stores no cache pages."""

    spec: engine.decoder.cache.Spec.Paged
    device: object
    count: int


def cache_layout(block_sizes: tuple[int, ...]) -> list[engine.decoder.cache.Spec]:
    """A paged cache for each of the request block sizes."""
    return [
        engine.decoder.cache.Spec.Paged([layer], size, 64) for layer, size in enumerate(block_sizes)
    ]


def recurrent_layout() -> list[engine.decoder.cache.Spec]:
    """A cache no block table addresses."""
    return [engine.decoder.cache.Spec.Recurrent([0], 64)]


@dataclass(slots=True)
class Model:
    """A decoder-call recorder that drafts the token after the one each kept row appends, and
    refuses a call as the engine does: past its rows or prompt slots, writing a cache slot twice,
    or naming a block past the cache."""

    window: int = 2048
    rows: int = 8
    prompt_slots: int | None = None
    cache: list[engine.decoder.cache.Spec] = field(default_factory=lambda: cache_layout((16,)))
    calls: list[list[Seq]] = field(default_factory=list)

    @property
    def spec(self) -> Model:
        return self

    def metadata(self, sequences: list[Seq], caches: list[Cache]) -> Metadata:
        assert len(caches) == len(self.cache)
        return Metadata(list(sequences))

    def forward(
        self, device: object, input: Input, metadata: Metadata, caches: list[Cache]
    ) -> Tensor:
        assert device is DEVICE
        tokens = input.tokens.buffer.tolist()
        assert all(0 <= token < VOCABULARY for token in tokens)
        assert sum(seq.len for seq in metadata.sequences) == len(tokens) <= self.rows
        prompts = sum(seq.len > 1 for seq in metadata.sequences)
        assert self.prompt_slots is None or prompts <= self.prompt_slots, prompts
        written: set[tuple[int, int]] = set()
        for seq in metadata.sequences:
            for at, (blocks, cache) in enumerate(zip(seq.blocks, caches, strict=True)):
                assert all(0 <= block < cache.count for block in blocks), blocks
                size = cache.spec.block_size
                for position in range(seq.past, seq.past + seq.len):
                    cell = (at, blocks[position // size] * size + position % size)
                    assert cell not in written, "two appended positions share a cache slot"
                    written.add(cell)
        self.calls.append(list(metadata.sequences))
        drafts: list[int] = []
        start = 0
        for seq in metadata.sequences:
            assert isinstance(seq.keep, engine.decoder.Keep.Range)
            rows = range(seq.keep.start, seq.keep.stop)
            drafts.extend((tokens[start + row] + 1) % VOCABULARY for row in rows)
            start += seq.len
        return Tensor(np.asarray(drafts, dtype=np.int32))


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Model:
    """A host-only decoder call recorder; it does not model or execute an RNGD kernel."""
    fake = SimpleNamespace(
        Tensor=Tensor,
        decoder=SimpleNamespace(
            Sequence=Seq,
            Input=Input,
            Cache=Cache,
            cache=engine.decoder.cache,
            Keep=engine.decoder.Keep,
        ),
    )
    monkeypatch.setattr(drafting, "engine", fake)
    monkeypatch.setattr(plugin, "engine", fake)
    return Model()


def session_of(model: Model, mask: int | None = None) -> DraftSession:
    """A session over the recorder's caches."""
    return DraftSession(model.cache, DEVICE, BLOCKS, VOCABULARY, mask)


def propose(session: DraftSession, model: Model, *requests: DraftRequest) -> list[list[int]]:
    """The drafts of `requests` by the recorder."""
    causal = cast("engine.CausalLM[engine.device.Dram]", cast(object, model))
    return session.propose(causal, requests)


@pytest.mark.parametrize(
    ("tokens", "count", "reason"),
    [
        ((1,), -1, "draft count must be nonnegative"),
        ((), 1, "a draft request must contain at least one known token"),
    ],
    ids=["negative-count", "empty-tokens"],
)
def test_refuses_invalid_draft_request(tokens: tuple[int, ...], count: int, reason: str) -> None:
    """A malformed request is refused before the session plans a call."""
    with pytest.raises(ValueError) as error:
        _ = DraftRequest("sequence", tokens, ((0,),), count)
    assert str(error.value) == reason


def test_drafts_follow_the_previous_draft(model: Model) -> None:
    """Without a mask each draft is the next call's token, whether the calls' rows adjoin or not."""
    requests = (
        DraftRequest("first", (1, 2), ((3,),), 3),
        DraftRequest("second", (4,), ((4,),), 1),
        DraftRequest("third", (3,), ((5,),), 3),
    )

    assert propose(session_of(model), model, *requests) == [[3, 4, 0], [0], [4, 0, 1]]


def test_masked_positions_draft_in_the_calls_that_append_the_tokens(model: Model) -> None:
    """With a mask one call drafts from the last known token and from each mask after it."""
    request = DraftRequest("sequence", (1, 2), ((3,),), 3)

    assert propose(session_of(model, mask=3), model, request) == [[3, 4, 4]]
    assert len(model.calls) == 1


def test_session_rebuilds_prefix_after_block_table_change(model: Model) -> None:
    session = session_of(model)
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3), ((3, 4),), 1))
    model.calls.clear()
    session.retire("sequence")
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 4), ((8, 9),), 1))

    request = model.calls[0][0]
    assert request.past == 0
    assert request.blocks == ((8, 9),)


def test_session_reuses_prefix_when_decode_appends_blocks(model: Model) -> None:
    """An append-only block-table extension preserves the already written draft prefix."""
    model.cache = cache_layout((2,))
    session = session_of(model, mask=3)
    _ = propose(session, model, DraftRequest("sequence", (1, 2), ((3,),), 1))
    model.calls.clear()
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 0), ((3, 4),), 1))

    assert model.calls[0][0].past == 2
    assert model.calls[0][0].blocks == ((3, 4),)


@pytest.mark.parametrize("reset", [False, True], ids=["retire", "reset"])
def test_session_retires_reused_sequence_and_cache_block(model: Model, reset: bool) -> None:
    """A recycled request ID and block ID cannot reuse the previous owner's draft prefix."""
    session = session_of(model)
    _ = propose(session, model, DraftRequest("reused", (1, 2, 3), ((7, 8),), 1))
    if reset:
        session.reset()
    else:
        session.retire("reused")
    model.calls.clear()
    _ = propose(session, model, DraftRequest("reused", (3, 2, 1, 0), ((7, 8),), 1))

    assert model.calls[0][0].past == 0


def test_session_reuses_only_the_known_prefix(model: Model) -> None:
    """A cold cache replays input; a warm mask cache reuses the prefix it wrote."""
    session = session_of(model, mask=3)
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3), ((3, 4),), 2))
    assert model.calls[0][0].past == 0
    model.calls.clear()

    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 0), ((3, 4),), 2))
    assert model.calls[0][0].past == 3


def test_session_retains_only_the_active_prefixes(model: Model) -> None:
    """A request missing from a step's batch rebuilds its prefix when its ID returns."""
    session = session_of(model)
    kept = DraftRequest("kept", (1, 2, 3), ((3,),), 1)
    dropped = DraftRequest("dropped", (1, 2, 3), ((4,),), 1)
    _ = propose(session, model, kept, dropped)
    model.calls.clear()

    session.retain(["kept"])
    _ = propose(session, model, kept, dropped)

    assert [row.past for row in model.calls[0]] == [2, 0]


def test_session_refuses_a_malformed_batch(model: Model) -> None:
    """A repeated request, or tables of another number of caches, reach no call."""
    session = session_of(model)
    request = DraftRequest("sequence", (1, 2), ((3,),), 1)
    with pytest.raises(ValueError, match="each sequence at most once"):
        _ = propose(session, model, request, request)
    with pytest.raises(ValueError, match="got 2 request tables for 1 draft caches"):
        _ = propose(session, model, DraftRequest("sequence", (1, 2), ((3,), (4,)), 1))
    assert model.calls == []


def test_session_rebuilds_after_failed_proposal(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed draft call cannot leave prefix metadata that skips rebuilding its cache."""
    session = session_of(model)
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3), ((3, 4),), 1))

    def fail(*_args: object) -> Tensor:
        raise RuntimeError("draft forward failed")

    with monkeypatch.context() as patch:
        patch.setattr(Model, "forward", fail)
        with pytest.raises(RuntimeError, match="draft forward failed"):
            _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 0), ((3, 4),), 2))

    model.calls.clear()
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 0, 1), ((3, 4),), 1))

    assert model.calls[0][0].past == 0


def test_session_refuses_a_model_of_another_cache_layout(model: Model) -> None:
    """A model whose cache differs from the session's cannot write into it."""
    session = session_of(model)
    model.cache = cache_layout((32,))

    with pytest.raises(ValueError, match="cache layout differs"):
        _ = propose(session, model, DraftRequest("sequence", (1, 2, 3), ((3,),), 1))
    assert model.calls == []


def test_zero_drafts_skip_the_decoder(model: Model) -> None:
    request = DraftRequest("sequence", (1,), ((0,),), 0)

    assert propose(session_of(model), model, request) == [[]]
    assert model.calls == []


def test_session_refuses_a_recurrent_cache(model: Model) -> None:
    model.cache = recurrent_layout()

    with pytest.raises(ValueError, match="requires paged attention caches"):
        _ = session_of(model)


def test_session_clips_drafts_to_remaining_context(model: Model) -> None:
    model.window = 5
    request = DraftRequest("sequence", (1, 2, 3, 0), ((0,),), 3)

    assert len(propose(session_of(model), model, request)[0]) == 2


def test_session_clips_drafts_to_every_cache_capacity(model: Model) -> None:
    model.cache = cache_layout((16, 8))
    request = DraftRequest("sequence", (1, 2, 3, 0, 1), ((10, 11), (20,)), 6)

    assert len(propose(session_of(model), model, request)[0]) == 4
    assert all(seq.blocks == request.blocks for call in model.calls for seq in call)


def test_session_keeps_each_call_within_prompt_slots(model: Model) -> None:
    """More multi-row requests than a call's prompt slots take more calls, not a refused one."""
    model.rows, model.prompt_slots = 64, 8
    requests = tuple(
        DraftRequest(f"sequence-{index}", (1, 2, 0), ((index,),), 2) for index in range(9)
    )

    drafts = propose(session_of(model, mask=3), model, *requests)

    assert all(len(proposed) == 2 for proposed in drafts)
    assert len(model.calls) == 2


@pytest.mark.parametrize("mask", [None, 3], ids=["sequential", "parallel"])
def test_session_writes_a_shared_prefix_block_once_a_call(model: Model, mask: int | None) -> None:
    """Cold requests whose tables share a prefix block, as prefix caching shares it, write it in
    separate calls, and a request sharing none still joins the first."""
    # Rows for every request's prompt in one call, so only the shared block separates them.
    model.rows = 64
    # The prompt fills the shared block, as prefix caching shares full blocks only.
    prompt = (*(1, 2, 0, 1) * 4, 1)
    requests = (
        DraftRequest("first", prompt, ((5, 6),), 2),
        DraftRequest("second", prompt, ((5, 7),), 2),
        DraftRequest("other", prompt, ((8, 9),), 2),
    )

    drafts = propose(session_of(model, mask), model, *requests)

    assert all(len(proposed) == 2 for proposed in drafts)
    assert [request.blocks for request in model.calls[0]] == [((5, 6),), ((8, 9),)]
    assert [request.blocks for request in model.calls[1]] == [((5, 7),)]


def limits(cache: list[engine.decoder.cache.Spec], window: int = 2048) -> engine.decoder.Spec:
    """Decoder limits without a loaded model."""
    return cast(engine.decoder.Spec, cast(object, SimpleNamespace(cache=cache, window=window)))


def test_validates_vocabulary_cache_layout_and_context() -> None:
    target = limits(cache_layout((16, 32)))

    validate_draft_vocabulary(2, 2)
    validate_draft_decoder(target, limits(cache_layout((16, 32))), 2048)

    with pytest.raises(ValueError, match="draft vocabulary size"):
        validate_draft_vocabulary(2, 3)
    with pytest.raises(ValueError, match="block sizes differ"):
        validate_draft_decoder(target, limits(cache_layout((16, 16))), 2048)
    with pytest.raises(ValueError, match="shorter than required context"):
        validate_draft_decoder(target, limits(cache_layout((16, 32)), window=1024), 2048)
    with pytest.raises(ValueError, match="paged attention caches"):
        validate_draft_decoder(target, limits(recurrent_layout()), 2048)


@pytest.mark.parametrize(
    ("config", "token"),
    [
        ({"dflash_config": {"mask_token_id": 1}, "mask_token_id": 2, "pard_token": 3}, 1),
        ({"dflash_config": {"mask_token_id": None}, "mask_token_id": 2}, None),
        ({"dflash_config": {"block_size": 16}, "mask_token_id": 2}, 2),
        ({"mask_token_id": 0, "dspark_noise_token_id": 4}, 0),
        ({"mask_token_id": None, "pard_token": 3}, 3),
        ({"dspark_noise_token_id": 4, "pard_token": 3, "ptd_token_id": 5}, 4),
        ({"pard_token": 3, "ptd_token_id": 5}, 3),
        ({"pard_token": None, "ptd_token_id": 3}, None),
        ({"ptd_token_id": 7}, 7),
        ({}, None),
    ],
    ids=[
        "dflash",
        "dflash-unset",
        "dflash-without-mask",
        "mask",
        "mask-unset",
        "dspark",
        "pard",
        "pard-unset",
        "ptd",
        "none",
    ],
)
def test_reads_the_first_mask_key(config: dict[str, object], token: int | None) -> None:
    """The first mask key present decides, even when it names no token."""
    assert resolve_mask_token(config, 8) == token


@pytest.mark.parametrize(
    "config",
    [
        {"pard_token": 8},
        {"pard_token": -1},
        {"pard_token": True},
        {"pard_token": "2"},
        {"mask_token_id": 8, "pard_token": 3},
    ],
    ids=["past", "negative", "bool", "string", "before-a-valid-one"],
)
def test_refuses_a_mask_token_outside_the_vocabulary(config: dict[str, object]) -> None:
    """The key that decides is refused, not passed over for a later valid one."""
    with pytest.raises(ValueError, match="mask token ID"):
        _ = resolve_mask_token(config, 8)
