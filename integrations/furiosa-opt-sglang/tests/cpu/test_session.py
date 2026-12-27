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
from furiosa_opt_sglang import decoder as plugin
from furiosa_opt_sglang.speculative import session as drafting
from furiosa_opt_sglang.speculative.compatibility import (
    resolve_mask_token,
    validate_draft_decoder,
    validate_draft_vocabulary,
)
from furiosa_opt_sglang.speculative.session import DraftRequest, DraftSession

BLOCKS = 32
VOCABULARY = 5
DEVICE = cast(engine.Device, object())


@dataclass(frozen=True, slots=True)
class DramBuffer:
    """Host stand-in for the device buffer a gathered token operand starts from."""

    device: object
    size: int


@dataclass(frozen=True, slots=True)
class Tensor:
    """Host stand-in for token tensors; it has no device or kernel behavior."""

    values: tuple[int, ...]

    @staticmethod
    def from_dlpack(value: NDArray[np.int32]) -> Tensor:
        return Tensor(tuple(int(item) for item in value))

    @staticmethod
    def from_buffer(buffer: DramBuffer, shape: list[int], dtype: str) -> Tensor:
        assert dtype == "int32" and shape == [buffer.size // 4]
        return Tensor((-1,) * shape[0])

    def to_device(self, device: object) -> Tensor:
        assert device is DEVICE
        return self

    def to_host(self, device: object) -> Tensor:
        assert device is DEVICE
        return self

    def splice(self, device: object, runs: Sequence[tuple[int, Tensor]]) -> Tensor:
        assert device is DEVICE
        values = list(self.values)
        for offset, run in runs:
            values[offset : offset + len(run.values)] = run.values
        return Tensor(tuple(values))

    def numpy(self) -> NDArray[np.int32]:
        return np.asarray(self.values, dtype=np.int32)

    def __getitem__(self, rows: slice) -> Tensor:
        return Tensor(self.values[rows])


@dataclass(frozen=True, slots=True)
class Slot:
    blocks: tuple[int, ...]

    @staticmethod
    def paged(blocks: Sequence[int]) -> Slot:
        return Slot(tuple(blocks))


@dataclass(frozen=True, slots=True)
class History:
    tokens: int
    groups: list[Slot]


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
    history: History
    keep: range

    @property
    def rows(self) -> tuple[tuple[int, ...], ...]:
        return tuple(slot.blocks for slot in self.history.groups)


@dataclass(frozen=True, slots=True)
class Batch:
    input: Input
    sequences: list[Seq]


@dataclass(slots=True)
class Cache:
    """Allocation metadata only; the host stand-in stores no cache pages."""

    spec: object
    device: object
    blocks: int


def cache_layout(block_sizes: tuple[int, ...]) -> SimpleNamespace:
    """Paged attention groups with the supplied request block sizes."""
    return SimpleNamespace(
        pools=[SimpleNamespace(block=size) for size in block_sizes],
        groups=[
            SimpleNamespace(pool=index, kind=engine.decoder.Kind.Paged())
            for index in range(len(block_sizes))
        ],
    )


def recurrent_layout() -> SimpleNamespace:
    """A cache no block table addresses."""
    return SimpleNamespace(
        pools=[SimpleNamespace(block=16)],
        groups=[SimpleNamespace(pool=0, kind=engine.decoder.Kind.Recurrent())],
    )


@dataclass(slots=True)
class Model:
    """A decoder-call recorder that drafts the token after the one each kept row appends, and
    refuses a call as the engine does: past its rows or prompt slots, writing a cache slot twice,
    or naming a block past the cache."""

    window: int = 2048
    rows: int = 8
    prompt_slots: int | None = None
    cache: SimpleNamespace = field(default_factory=lambda: cache_layout((16,)))
    calls: list[list[Seq]] = field(default_factory=list)

    @property
    def spec(self) -> SimpleNamespace:
        return SimpleNamespace(limits=self)

    def forward(self, device: object, cache: Cache, batch: Batch) -> Tensor:
        assert device is DEVICE
        tokens = batch.input.tokens.values
        assert all(0 <= token < VOCABULARY for token in tokens)
        assert sum(seq.len for seq in batch.sequences) == len(tokens) <= self.rows
        prompts = sum(seq.len > 1 for seq in batch.sequences)
        assert self.prompt_slots is None or prompts <= self.prompt_slots, prompts
        written: set[tuple[int, int]] = set()
        for seq in batch.sequences:
            for group, (slot, pool) in enumerate(
                zip(seq.history.groups, self.cache.pools, strict=True)
            ):
                assert all(0 <= block < cache.blocks for block in slot.blocks), slot.blocks
                for position in range(seq.history.tokens, seq.history.tokens + seq.len):
                    block = slot.blocks[position // pool.block]
                    cell = (group, block * pool.block + position % pool.block)
                    assert cell not in written, "two appended positions share a cache slot"
                    written.add(cell)
        self.calls.append(list(batch.sequences))
        drafts: list[int] = []
        start = 0
        for seq in batch.sequences:
            drafts.extend((tokens[start + row] + 1) % VOCABULARY for row in seq.keep)
            start += seq.len
        return Tensor(tuple(drafts))


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Model:
    """A host-only decoder call recorder; it does not model or execute an RNGD kernel."""
    fake = SimpleNamespace(
        Tensor=Tensor,
        DramBuffer=DramBuffer,
        decoder=SimpleNamespace(
            Batch=Batch, Sequence=Seq, History=History, Slot=Slot, Input=Input, Cache=Cache
        ),
    )
    monkeypatch.setattr(drafting, "engine", fake)
    monkeypatch.setattr(plugin, "engine", fake)
    return Model()


def session_of(model: Model, mask: int | None = None) -> DraftSession[str]:
    """A session over the recorder's cache."""
    cache = cast(engine.decoder.CacheSpec, model.cache)
    return DraftSession(cache, DEVICE, BLOCKS, VOCABULARY, mask)


def propose(
    session: DraftSession[str], model: Model, *requests: DraftRequest[str]
) -> tuple[tuple[int, ...], ...]:
    """The drafts of `requests` by the recorder."""
    causal = cast("engine.CausalLM[engine.device.Dram]", cast(object, model))
    return session.propose(causal, requests)


@pytest.mark.parametrize(
    ("tokens", "reusable", "count", "reason"),
    [
        ((1,), 0, -1, "draft count must be nonnegative"),
        ((), 0, 1, "a draft request must contain at least one known token"),
        ((1,), -1, 1, "reusable prefix length must lie within the known tokens"),
        ((1,), 2, 1, "reusable prefix length must lie within the known tokens"),
    ],
    ids=["negative-count", "empty-tokens", "negative-prefix", "long-prefix"],
)
def test_refuses_invalid_draft_request(
    tokens: tuple[int, ...], reusable: int, count: int, reason: str
) -> None:
    """A malformed request is refused before the session plans a call."""
    with pytest.raises(ValueError) as error:
        _ = DraftRequest("sequence", tokens, reusable, ((0,),), count)
    assert str(error.value) == reason


def test_drafts_follow_the_previous_draft(model: Model) -> None:
    """Without a mask each draft is the next call's token, whether the calls' rows adjoin or not."""
    requests = (
        DraftRequest("first", (1, 2), 0, ((3,),), 3),
        DraftRequest("second", (4,), 0, ((4,),), 1),
        DraftRequest("third", (3,), 0, ((5,),), 3),
    )

    assert propose(session_of(model), model, *requests) == ((3, 4, 0), (0,), (4, 0, 1))


def test_masked_positions_draft_in_the_calls_that_append_the_tokens(model: Model) -> None:
    """With a mask one call drafts from the last known token and from each mask after it."""
    request = DraftRequest("sequence", (1, 2), 0, ((3,),), 3)

    assert propose(session_of(model, mask=3), model, request) == ((3, 4, 4),)
    assert len(model.calls) == 1


def test_session_rebuilds_prefix_after_block_table_change(model: Model) -> None:
    session = session_of(model)
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3), 0, ((3, 4),), 1))
    model.calls.clear()
    session.retire("sequence")
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 4), 3, ((8, 9),), 1))

    request = model.calls[0][0]
    assert request.history.tokens == 0
    assert request.rows == ((8, 9),)


def test_session_reuses_prefix_when_decode_appends_blocks(model: Model) -> None:
    """An append-only block-table extension preserves the already written draft prefix."""
    model.cache = cache_layout((2,))
    session = session_of(model, mask=3)
    _ = propose(session, model, DraftRequest("sequence", (1, 2), 1, ((3,),), 1))
    model.calls.clear()
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 0), 2, ((3, 4),), 1))

    assert model.calls[0][0].history.tokens == 2
    assert model.calls[0][0].rows == ((3, 4),)


@pytest.mark.parametrize("reset", [False, True], ids=["retire", "reset"])
def test_session_retires_reused_sequence_and_cache_block(model: Model, reset: bool) -> None:
    """A recycled request ID and block ID cannot reuse the previous owner's draft prefix."""
    session = session_of(model)
    _ = propose(session, model, DraftRequest("reused", (1, 2, 3), 2, ((7, 8),), 1))
    if reset:
        session.reset()
    else:
        session.retire("reused")
    model.calls.clear()
    _ = propose(session, model, DraftRequest("reused", (3, 2, 1, 0), 3, ((7, 8),), 1))

    assert model.calls[0][0].history.tokens == 0


def test_session_reuses_only_the_known_prefix(model: Model) -> None:
    """A cold cache replays input; a warm mask cache reuses the prefix the target guarantees."""
    session = session_of(model, mask=3)
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3), 2, ((3, 4),), 2))
    assert model.calls[0][0].history.tokens == 0
    model.calls.clear()

    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 0), 3, ((3, 4),), 2))
    assert model.calls[0][0].history.tokens == 3
    model.calls.clear()

    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 0), 0, ((3, 4),), 2))
    assert model.calls[0][0].history.tokens == 0


def test_session_rebuilds_after_failed_proposal(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed draft call cannot leave prefix metadata that skips rebuilding its cache."""
    session = session_of(model)
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3), 0, ((3, 4),), 1))

    def fail(*_args: object) -> Tensor:
        raise RuntimeError("draft forward failed")

    with monkeypatch.context() as patch:
        patch.setattr(Model, "forward", fail)
        with pytest.raises(RuntimeError, match="draft forward failed"):
            _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 0), 3, ((3, 4),), 2))

    model.calls.clear()
    _ = propose(session, model, DraftRequest("sequence", (1, 2, 3, 0, 1), 4, ((3, 4),), 1))

    assert model.calls[0][0].history.tokens == 0


def test_session_refuses_a_model_of_another_cache_layout(model: Model) -> None:
    """A model whose cache differs from the session's cannot write into it."""
    session = session_of(model)
    model.cache = cache_layout((32,))

    with pytest.raises(ValueError, match="cache layout differs"):
        _ = propose(session, model, DraftRequest("sequence", (1, 2, 3), 0, ((3,),), 1))
    assert model.calls == []


def test_zero_drafts_skip_the_decoder(model: Model) -> None:
    request = DraftRequest("sequence", (1,), 0, ((0,),), 0)

    assert propose(session_of(model), model, request) == ((),)
    assert model.calls == []


def test_session_refuses_recurrent_cache_groups(model: Model) -> None:
    model.cache = recurrent_layout()

    with pytest.raises(ValueError, match="requires paged attention cache groups"):
        _ = session_of(model)


def test_session_clips_drafts_to_remaining_context(model: Model) -> None:
    model.window = 5
    request = DraftRequest("sequence", (1, 2, 3, 0), 0, ((0,),), 3)

    assert len(propose(session_of(model), model, request)[0]) == 2


def test_session_clips_drafts_to_every_cache_group_capacity(model: Model) -> None:
    model.cache = cache_layout((16, 8))
    request = DraftRequest("sequence", (1, 2, 3, 0, 1), 0, ((10, 11), (20,)), 6)

    assert len(propose(session_of(model), model, request)[0]) == 4
    assert all(seq.rows == request.blocks for call in model.calls for seq in call)


def test_session_keeps_each_call_within_prompt_slots(model: Model) -> None:
    """More multi-row requests than a call's prompt slots take more calls, not a refused one."""
    model.rows, model.prompt_slots = 64, 8
    requests = tuple(
        DraftRequest(f"sequence-{index}", (1, 2, 0), 0, ((index,),), 2) for index in range(9)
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
        DraftRequest("first", prompt, 0, ((5, 6),), 2),
        DraftRequest("second", prompt, 0, ((5, 7),), 2),
        DraftRequest("other", prompt, 0, ((8, 9),), 2),
    )

    drafts = propose(session_of(model, mask), model, *requests)

    assert all(len(proposed) == 2 for proposed in drafts)
    assert [request.rows for request in model.calls[0]] == [((5, 6),), ((8, 9),)]
    assert [request.rows for request in model.calls[1]] == [((5, 7),)]


def limits(cache: SimpleNamespace, window: int = 2048) -> engine.decoder.Limits:
    """Decoder limits without a loaded model."""
    return cast(engine.decoder.Limits, cast(object, SimpleNamespace(cache=cache, window=window)))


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
    with pytest.raises(ValueError, match="paged attention cache groups"):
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
