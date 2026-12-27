"""Framework-neutral draft compatibility and cache sizing contracts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

import furiosa_opt_models as engine
import furiosa_opt_models.speculative as engine_speculative
from furiosa_opt_models.speculative import (
    DraftRequest,
    cache_blocks_for_memory,
    cache_memory_budget,
    draft_blocks_for_shared_budget,
    resolve_mask_token,
    validate_draft_decoder,
    validate_draft_vocabulary,
    validate_mask_token,
)


@dataclass(frozen=True, slots=True)
class HbmBuffer:
    """Host stand-in for device buffers allocated for mixed sequential batches."""

    device: object
    size: int


@dataclass(frozen=True, slots=True)
class Tensor:
    """Host stand-in for engine token tensors; it has no device or kernel behavior."""

    values: tuple[int, ...]

    @staticmethod
    def from_dlpack(value: NDArray[np.int32]) -> Tensor:
        return Tensor(tuple(int(cast(np.int32, item)) for item in value))

    @staticmethod
    def from_buffer(buffer: HbmBuffer, shape: list[int], dtype: str) -> Tensor:
        assert dtype == "int32"
        assert len(shape) == 1 and buffer.size == shape[0] * 4
        return Tensor((0,) * shape[0])

    def to_hbm(self, _device: object) -> Tensor:
        return self

    def to_host(self) -> Tensor:
        return self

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
class Override:
    offset: int
    rows: Tensor


@dataclass(frozen=True, slots=True)
class Input:
    tokens: Tensor

    @staticmethod
    def ids(ids: Tensor) -> Input:
        return Input(ids)

    @staticmethod
    def mixed(ids: Tensor, overrides: Sequence[Override]) -> Input:
        values = list(ids.values)
        for override in overrides:
            end = override.offset + len(override.rows.values)
            values[override.offset : end] = override.rows.values
        return Input(Tensor(tuple(values)))


@dataclass(frozen=True, slots=True)
class Seq:
    """A sequence recorded by the host stand-in decoder."""

    len: int
    history: History
    keep: engine.decoder.Keep | range = field(default_factory=lambda: engine.decoder.Keep.LAST)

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


@dataclass(slots=True)
class Model:
    """A decoder-call recorder returning one zero for each row the session asks it to keep, which
    refuses a call as the engine does: past its rows or prompt slots, writing a cache slot twice,
    or naming a block past the cache."""

    window: int = 2048
    rows: int = 8
    prompt_slots: int | None = None
    output: engine.decoder.Output = field(default_factory=lambda: engine.decoder.Output.TOKENS)
    cache: SimpleNamespace = field(default_factory=lambda: cache_layout((16,)))
    calls: list[list[Seq]] = field(default_factory=list)

    def forward(self, cache: Cache, batch: Batch) -> Tensor:
        assert sum(seq.len for seq in batch.sequences) == len(batch.input.tokens.values)
        assert len(batch.input.tokens.values) <= self.rows
        prompts = sum(seq.len > 1 for seq in batch.sequences)
        assert self.prompt_slots is None or prompts <= self.prompt_slots, prompts
        written: set[tuple[int, int]] = set()
        for seq in batch.sequences:
            for group, (slot, pool) in enumerate(
                zip(seq.history.groups, self.cache.pools, strict=True)
            ):
                assert all(0 <= block < cache.blocks for block in slot.blocks), slot.blocks
                for position in range(seq.history.tokens, seq.history.tokens + seq.len):
                    cell = (group, slot.blocks[position // pool.block] * pool.block)
                    cell = (group, cell[1] + position % pool.block)
                    assert cell not in written, "two appended positions share a cache slot"
                    written.add(cell)
        self.calls.append(list(batch.sequences))
        kept = 0
        for seq in batch.sequences:
            match seq.keep:
                case range():
                    kept += len(seq.keep)
                case engine.decoder.Keep.ALL:
                    kept += seq.len
                case engine.decoder.Keep.LAST:
                    kept += 1
                case engine.decoder.Keep.NONE:
                    pass
        return Tensor((0,) * kept)


BLOCKS = 32


def decoder_of(model: Model) -> engine.Decoder[engine.Hbm]:
    """The recorder as the decoder a session proposes with."""
    return cast(engine.Decoder[engine.Hbm], cast(object, model))


def cache_layout(block_sizes: tuple[int, ...]) -> SimpleNamespace:
    """Paged attention groups with the supplied request block sizes."""
    return SimpleNamespace(
        pools=[SimpleNamespace(block=size, bytes=8) for size in block_sizes],
        groups=[
            SimpleNamespace(
                pool=index,
                kind=engine.decoder.Kind.Paged(),
                layers=range(1),
                window=None,
            )
            for index in range(len(block_sizes))
        ],
    )


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Model:
    """A host-only decoder call recorder; it does not model or execute an RNGD kernel."""
    fake = SimpleNamespace(
        Tensor=Tensor,
        HbmBuffer=HbmBuffer,
        decoder=SimpleNamespace(
            Batch=Batch,
            Sequence=Seq,
            History=History,
            Slot=Slot,
            Input=Input,
            Override=Override,
            Cache=Cache,
            Kind=engine.decoder.Kind,
            Keep=engine.decoder.Keep,
            Output=engine.decoder.Output,
        ),
    )
    monkeypatch.setattr(engine_speculative, "engine", fake)
    return Model()


def decoder(block_sizes: tuple[int, ...], window: int = 2048) -> engine.Decoder[engine.Storage]:
    """A token decoder exposing cache metadata without loading a device model."""
    return cast(
        engine.Decoder[engine.Storage],
        cast(
            object,
            SimpleNamespace(
                output=engine.decoder.Output.TOKENS,
                window=window,
                cache=SimpleNamespace(
                    pools=[SimpleNamespace(block=size) for size in block_sizes],
                    groups=[
                        SimpleNamespace(pool=index, kind=engine.decoder.Kind.Paged())
                        for index in range(len(block_sizes))
                    ],
                ),
            ),
        ),
    )


def cache_spec(capacity: int = 2**31 // 8) -> engine.decoder.CacheSpec:
    """Two cache groups whose five layer pages span 32 bytes per shared request block."""
    return cast(
        engine.decoder.CacheSpec,
        cast(
            object,
            SimpleNamespace(
                pools=[SimpleNamespace(bytes=8), SimpleNamespace(bytes=4)],
                groups=[
                    SimpleNamespace(pool=0, layers=range(3)),
                    SimpleNamespace(pool=1, layers=range(2)),
                ],
                capacity=capacity,
                blocks=lambda memory: min(memory // 32, capacity),
            ),
        ),
    )


@pytest.mark.parametrize(
    ("tokens", "reusable", "count", "reason"),
    [
        ((1,), 0, -1, "draft count must be a nonnegative integer"),
        ((1,), 0, True, "draft count must be a nonnegative integer"),
        ((), 0, 1, "a draft request must contain at least one known token"),
        ((1,), -1, 1, "reusable prefix length must lie within the known tokens"),
        ((1,), 2, 1, "reusable prefix length must lie within the known tokens"),
    ],
    ids=["negative-count", "boolean-count", "empty-tokens", "negative-prefix", "long-prefix"],
)
def test_refuses_invalid_draft_request(
    tokens: tuple[int, ...], reusable: int, count: int, reason: str
) -> None:
    """Reject malformed request boundaries before an adapter sends them to the engine."""
    with pytest.raises(ValueError) as error:
        _ = DraftRequest("sequence", tokens, reusable, ((0,),), count)
    assert str(error.value) == reason


def test_session_rebuilds_prefix_after_block_table_change(model: Model) -> None:
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        5,
    )
    first = DraftRequest("sequence", (1, 2, 3), 0, ((3, 4),), 1)
    changed = DraftRequest("sequence", (1, 2, 3, 4), 3, ((8, 9),), 1)

    _ = session.propose(decoder_of(model), (first,))
    model.calls.clear()
    session.retire("sequence")
    _ = session.propose(decoder_of(model), (changed,))

    request = model.calls[0][0]
    assert request.history.tokens == 0
    assert request.rows == ((8, 9),)


def test_session_reuses_prefix_when_decode_appends_blocks(model: Model) -> None:
    """An append-only block-table extension preserves the already written draft prefix."""
    model.cache = cache_layout((2,))
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
        mask=3,
    )
    first = DraftRequest("sequence", (1, 2), 1, ((3,),), 1)
    appended = DraftRequest("sequence", (1, 2, 0), 2, ((3, 4),), 1)

    _ = session.propose(decoder_of(model), (first,))
    model.calls.clear()
    _ = session.propose(decoder_of(model), (appended,))

    assert model.calls[0][0].history.tokens == 2
    assert model.calls[0][0].rows == ((3, 4),)


@pytest.mark.parametrize("reset", [False, True], ids=["retire", "reset"])
def test_session_retires_reused_sequence_and_cache_block(model: Model, reset: bool) -> None:
    """A recycled request ID and block ID cannot reuse the previous owner's draft prefix."""
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
    )
    first = DraftRequest("reused", (1, 2, 3), 2, ((7, 8),), 1)
    replacement = DraftRequest("reused", (3, 2, 1, 0), 3, ((7, 8),), 1)

    _ = session.propose(decoder_of(model), (first,))
    if reset:
        session.reset()
    else:
        session.retire("reused")
    model.calls.clear()
    _ = session.propose(decoder_of(model), (replacement,))

    assert model.calls[0][0].history.tokens == 0
    assert model.calls[0][0].rows == ((7, 8),)


def test_session_prefills_cold_cache_and_reuses_known_prefix(model: Model) -> None:
    """A cold cache replays input; a warm mask cache reuses only the known prefix."""
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
        mask=3,
    )
    first = DraftRequest("sequence", (1, 2, 3), 2, ((3, 4),), 2)

    _ = session.propose(decoder_of(model), (first,))

    assert model.calls[0][0].history.tokens == 0
    model.calls.clear()

    next_step = DraftRequest("sequence", (1, 2, 3, 0), 3, ((3, 4),), 2)
    _ = session.propose(decoder_of(model), (next_step,))

    assert model.calls[0][0].history.tokens == 3
    model.calls.clear()

    limited = DraftRequest("sequence", (1, 2, 3, 0), 0, ((3, 4),), 2)
    _ = session.propose(decoder_of(model), (limited,))

    assert model.calls[0][0].history.tokens == 0


def test_session_rebuilds_after_failed_proposal(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed draft call cannot leave prefix metadata that skips rebuilding its cache."""
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
    )
    first = DraftRequest("sequence", (1, 2, 3), 0, ((3, 4),), 1)
    _ = session.propose(decoder_of(model), (first,))
    model.calls.clear()

    def fail_after_cache_write(*_args: object) -> None:
        raise RuntimeError("draft forward failed")

    with monkeypatch.context() as patch:
        patch.setattr(session, "_draft_sequential", fail_after_cache_write)
        interrupted = DraftRequest("sequence", (1, 2, 3, 0), 3, ((3, 4),), 2)
        with pytest.raises(RuntimeError, match="draft forward failed"):
            _ = session.propose(decoder_of(model), (interrupted,))

    model.calls.clear()
    retry = DraftRequest("sequence", (1, 2, 3, 0, 1), 4, ((3, 4),), 1)
    _ = session.propose(decoder_of(model), (retry,))

    assert model.calls[0][0].history.tokens == 0


def test_session_refuses_a_model_of_another_cache_layout(model: Model) -> None:
    """A model whose cache differs from the session's cannot write into it."""
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
    )
    model.cache = cache_layout((32,))
    request = DraftRequest("sequence", (1, 2, 3), 0, ((3,),), 1)

    with pytest.raises(ValueError, match="cache layout differs"):
        _ = session.propose(decoder_of(model), (request,))
    assert model.calls == []


def test_zero_drafts_skip_the_decoder(model: Model) -> None:
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
    )
    request = DraftRequest("sequence", (1,), 0, ((0,),), 0)

    assert session.propose(decoder_of(model), (request,)) == ((),)
    assert model.calls == []


def test_session_refuses_recurrent_cache_groups(model: Model) -> None:
    model.cache = SimpleNamespace(
        pools=[SimpleNamespace(block=16)],
        groups=[SimpleNamespace(pool=0, kind=engine.decoder.Kind.Recurrent())],
    )

    with pytest.raises(ValueError, match="requires paged attention cache groups"):
        _ = engine_speculative.DraftSession[str](
            cast(engine.decoder.CacheSpec, model.cache),
            cast(engine.Device, cast(object, None)),
            BLOCKS,
            4,
        )


def test_session_clips_drafts_to_remaining_context(model: Model) -> None:
    model.window = 5
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
    )
    request = DraftRequest("sequence", (1, 2, 3, 0), 0, ((0,),), 3)

    assert len(session.propose(decoder_of(model), (request,))[0]) == 2


def test_session_clips_drafts_to_every_cache_group_capacity(model: Model) -> None:
    model.cache = cache_layout((16, 8))
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
    )
    request = DraftRequest("sequence", (1, 2, 3, 0, 1), 0, ((10, 11), (20,)), 6)

    assert len(session.propose(decoder_of(model), (request,))[0]) == 4
    assert all(call_request.rows == request.blocks for call in model.calls for call_request in call)


def test_validates_vocabulary_cache_layout_and_context() -> None:
    target = decoder((16, 32))
    draft = decoder((16, 32))

    validate_draft_vocabulary(2, 2)
    validate_draft_decoder(target, draft, 2048)

    with pytest.raises(ValueError, match="draft vocabulary size"):
        validate_draft_vocabulary(2, 3)
    with pytest.raises(ValueError, match="block sizes differ"):
        validate_draft_decoder(target, decoder((16, 16)), 2048)
    with pytest.raises(ValueError, match="shorter than required context"):
        validate_draft_decoder(target, decoder((16, 32), window=1024), 2048)
    with pytest.raises(ValueError, match="paged attention cache groups"):
        validate_draft_decoder(
            target,
            cast(
                engine.Decoder[engine.Storage],
                cast(
                    object,
                    SimpleNamespace(
                        output=engine.decoder.Output.TOKENS,
                        window=2048,
                        cache=SimpleNamespace(
                            pools=[SimpleNamespace(block=16)],
                            groups=[SimpleNamespace(pool=0, kind=engine.decoder.Kind.Recurrent())],
                        ),
                    ),
                ),
            ),
            2048,
        )


def test_validates_mask_ids() -> None:
    assert validate_mask_token(None, 3) is None
    assert validate_mask_token(0, 3) == 0
    assert validate_mask_token(2, 3) == 2

    for invalid in (True, -1, 3, "2"):
        with pytest.raises(ValueError, match="mask token ID"):
            _ = validate_mask_token(invalid, 3)


@pytest.mark.parametrize(
    ("config", "token"),
    [
        ({"dflash_config": {"mask_token_id": 1}, "mask_token_id": 2, "pard_token": 3}, 1),
        ({"dflash_config": {"mask_token_id": None}, "mask_token_id": 2}, None),
        ({"dflash_config": {"block_size": 16}, "mask_token_id": 2}, 2),
        ({"mask_token_id": 2, "dspark_noise_token_id": 4}, 2),
        ({"mask_token_id": None, "pard_token": 3}, 3),
        ({"dspark_noise_token_id": 4, "pard_token": 3, "ptd_token_id": 5}, 4),
        ({"pard_token": 3, "ptd_token_id": 5}, 3),
        ({"pard_token": None, "ptd_token_id": 3}, None),
        ({"ptd_token_id": 3}, 3),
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
def test_reads_the_mask_token_as_vllm_does(config: dict[str, object], token: int | None) -> None:
    """The first mask key vLLM's proposer reads decides, even when it names no token."""
    assert resolve_mask_token(config, 8) == token


@pytest.mark.parametrize(
    "config",
    [{"pard_token": 8}, {"pard_token": True}, {"mask_token_id": 8, "pard_token": 3}],
    ids=["past", "bool", "before-a-valid-one"],
)
def test_refuses_a_mask_token_past_the_vocabulary(config: dict[str, object]) -> None:
    """The key that decides is refused, not passed over for a later valid one."""
    with pytest.raises(ValueError, match="mask token ID"):
        _ = resolve_mask_token(config, 8)


def test_session_keeps_each_call_within_prompt_slots(model: Model) -> None:
    """More multi-row requests than a call's prompt slots take more calls, not a refused one."""
    model.rows, model.prompt_slots = 64, 8
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
        mask=3,
    )
    requests = tuple(
        DraftRequest(f"sequence-{index}", (1, 2, 0), 0, ((index,),), 2) for index in range(9)
    )

    assert all(len(drafts) == 2 for drafts in session.propose(decoder_of(model), requests))
    assert len(model.calls) == 2


@pytest.mark.parametrize("mask", [None, 3], ids=["sequential", "parallel"])
def test_session_writes_a_shared_prefix_block_once_a_call(model: Model, mask: int | None) -> None:
    """Cold requests whose tables share a prefix block, as prefix caching shares it, write it in
    separate calls, and a request sharing none still joins the first."""
    # Rows for every request's prompt in one call, so only the shared block separates them.
    model.rows = 64
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
        mask=mask,
    )
    # The prompt fills the shared block, as prefix caching shares full blocks only.
    prompt = (*(1, 2, 0, 1) * 4, 1)
    requests = (
        DraftRequest("first", prompt, 0, ((5, 6),), 2),
        DraftRequest("second", prompt, 0, ((5, 7),), 2),
        DraftRequest("other", prompt, 0, ((8, 9),), 2),
    )

    assert all(len(drafts) == 2 for drafts in session.propose(decoder_of(model), requests))
    assert [request.rows for request in model.calls[0]] == [((5, 6),), ((8, 9),)]
    assert [request.rows for request in model.calls[1]] == [((5, 7),)]


def test_cache_sizing_accounts_for_all_groups_and_capacities() -> None:
    cache, small = cache_spec(), cache_spec(capacity=5)

    assert cache_blocks_for_memory(900, cache) == 28
    assert cache_blocks_for_memory(-1, cache) == 0
    assert cache_blocks_for_memory(2**40, cache) == cache.capacity
    # Caches that share request blocks split the memory, and the smallest capacity bounds them.
    assert cache_blocks_for_memory(900, cache, cache) == 14
    assert cache_blocks_for_memory(900, cache, small) == 5
    assert draft_blocks_for_shared_budget(100, 16, cache) == 33
    assert draft_blocks_for_shared_budget(100, 16, small) == 5


def test_memory_budget_respects_headroom_and_workspace() -> None:
    assert cache_memory_budget(101, 101, 0.8) == 80
    assert cache_memory_budget(101, 101, 0.8, workspace=10) == 70

    for available, capacity, workspace in [(-1, 100, 0), (100, -1, 0), (100, 100, -1)]:
        with pytest.raises(ValueError, match="must be nonnegative"):
            _ = cache_memory_budget(available, capacity, 0.8, workspace=workspace)
