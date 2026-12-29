"""What a draft session asks of its model and keeps of its cache, on host stand-ins for the engine's
tensors and calls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TypeAlias, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder import draft, step
from furiosa_opt_vllm.decoder.draft import (
    DraftRequest,
    DraftSession,
    validate_draft_decoder,
)

BLOCKS = 32
VOCABULARY = 5
MASK = 4

CausalLM: TypeAlias = engine.CausalLM[engine.device.Dram]


class Device:
    """Copies between arrays that stand in for device buffers."""

    def copy(self, pairs: Sequence[tuple[Tensor, Tensor]]) -> None:
        for source, target in pairs:
            assert source.buffer.shape == target.buffer.shape
            target.buffer[:] = source.buffer


NPU = cast(engine.Device, cast(object, Device()))


@dataclass(frozen=True, slots=True)
class Tensor:
    """Token IDs on the host, each operation checking the device it is given; a slice shares its
    rows."""

    buffer: NDArray[np.int32]

    @staticmethod
    def from_dlpack(value: NDArray[np.int32]) -> Tensor:
        return Tensor(value.copy())

    @staticmethod
    def empty(shape: list[int], dtype: str, *, device: object) -> Tensor:
        assert dtype == "int32" and device is NPU
        return Tensor(np.full(shape, 0, dtype=np.int32))

    def to_device(self, npu: object) -> Tensor:
        assert npu is NPU
        return self

    def to_host(self, npu: object) -> Tensor:
        assert npu is NPU
        return self

    def numpy(self) -> NDArray[np.int32]:
        return self.buffer

    def __getitem__(self, rows: slice) -> Tensor:
        return Tensor(self.buffer[rows])


@dataclass(frozen=True, slots=True)
class Row:
    """One sequence's slice of a recorded call."""

    len: int
    past: int
    cache: list[engine.decoder.cache.Table]
    keep: engine.decoder.Keep

    @property
    def blocks(self) -> list[tuple[int, ...]]:
        """The block table of each cache."""
        tables = [
            table for table in self.cache if isinstance(table, engine.decoder.cache.Table.Paged)
        ]
        assert len(tables) == len(self.cache)
        return [tuple(table.blocks) for table in tables]


@dataclass(frozen=True, slots=True)
class Metadata:
    sequences: list[Row]

    def to_device(self, npu: object) -> Metadata:
        assert npu is NPU
        return self


def layout(*block_sizes: int) -> list[engine.decoder.cache.Spec]:
    """A paged cache for each block size."""
    return [
        engine.decoder.cache.Spec.Paged([layer], size, 64) for layer, size in enumerate(block_sizes)
    ]


@dataclass(slots=True)
class Model:
    """Records each call and selects, for each kept row, the token after the row's own. It refuses a
    call as the engine does: past its rows or prompt slots, writing a cache slot twice, or naming a
    block past the cache."""

    window: int = 2048
    rows: int = 8
    prompt_slots: int | None = None
    cache: list[engine.decoder.cache.Spec] = field(default_factory=lambda: layout(16))
    fails: bool = False
    calls: list[list[Row]] = field(default_factory=list)

    @property
    def spec(self) -> Model:
        return self

    def metadata(self, sequences: list[Row], caches: list[SimpleNamespace]) -> Metadata:
        assert len(caches) == len(self.cache)
        return Metadata(list(sequences))

    def forward(
        self, npu: object, input: Tensor, metadata: Metadata, caches: list[SimpleNamespace]
    ) -> Tensor:
        assert npu is NPU
        tokens = input.buffer.tolist()
        assert sum(row.len for row in metadata.sequences) == len(tokens) <= self.rows
        prompts = sum(row.len > 1 for row in metadata.sequences)
        assert self.prompt_slots is None or prompts <= self.prompt_slots
        sizes = [cache.spec.block_size for cache in caches]
        written = [
            (at, blocks[position // size], position % size)
            for row in metadata.sequences
            for at, (blocks, size) in enumerate(zip(row.blocks, sizes, strict=True))
            for position in range(row.past, row.past + row.len)
        ]
        assert len(set(written)) == len(written), "two appended positions share a cache slot"
        assert all(0 <= block < caches[at].count for at, block, _ in written)
        self.calls.append(list(metadata.sequences))
        if self.fails:
            raise RuntimeError("draft forward failed")
        selected: list[int] = []
        start = 0
        for row in metadata.sequences:
            own = tokens[start : start + row.len]
            match row.keep:
                case engine.decoder.Keep.Range(start=first, stop=stop):
                    kept = own[first:stop]
                case keep:
                    assert keep == engine.decoder.Keep.Last()
                    kept = own[-1:]
            selected += [(token + 1) % VOCABULARY for token in kept]
            start += row.len
        return Tensor(np.asarray(selected, dtype=np.int32))


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Model:
    """A recorder, in a session module whose engine is these stand-ins."""
    fake = SimpleNamespace(
        Tensor=Tensor,
        decoder=SimpleNamespace(
            Sequence=Row,
            Input=SimpleNamespace(ids=lambda ids: ids),
            Cache=lambda spec, _npu, blocks: SimpleNamespace(spec=spec, count=blocks),
            cache=engine.decoder.cache,
            Keep=engine.decoder.Keep,
        ),
    )
    monkeypatch.setattr(draft, "engine", fake)
    monkeypatch.setattr(step, "engine", fake)
    return Model()


def session(model: Model, mask: int | None = None) -> DraftSession:
    return DraftSession(model.cache, NPU, BLOCKS, VOCABULARY, mask)


def request(
    sequence: str, tokens: Sequence[int], blocks: tuple[tuple[int, ...], ...], drafts: int
) -> DraftRequest:
    return DraftRequest(sequence, np.asarray(tokens, dtype=np.int32), blocks, drafts)


def propose(drafting: DraftSession, model: Model, *requests: DraftRequest) -> list[list[int]]:
    """The proposal of `model`, whose record then holds this proposal's calls alone."""
    model.calls.clear()
    return drafting.propose(cast(CausalLM, cast(object, model)), requests)


def test_drafts_each_token_from_the_one_before(model: Model) -> None:
    """Sequential drafts follow each other, for requests that stop drafting at different steps."""
    drafting = session(model)
    first = request("first", (1, 2), ((0,),), 3)
    second = request("second", (3,), ((1,),), 1)
    third = request("third", (0,), ((2,),), 3)
    assert propose(drafting, model, first, second, third) == [[3, 4, 0], [4], [1, 2, 3]]


def test_drafts_from_masks_in_the_call_of_the_known_tokens(model: Model) -> None:
    """With a mask token one call selects the first draft from the last known row and the others
    from mask rows."""
    drafting = session(model, MASK)
    assert propose(drafting, model, request("a", (1, 2), ((0,),), 3)) == [[3, 0, 0]]
    assert [[row.len for row in call] for call in model.calls] == [[4]]


def test_splits_known_tokens_across_calls(model: Model) -> None:
    """Known and mask rows past one call's rows continue in the next, and keep every draft."""
    model.rows = 4
    drafting = session(model, MASK)
    assert propose(drafting, model, request("a", (0, 0, 0, 1, 2), ((0,),), 5)) == [[3, 0, 0, 0, 0]]
    assert [[row.len for row in call] for call in model.calls] == [[4], [4], [1]]


def test_reuses_the_known_prefix_as_blocks_append(model: Model) -> None:
    """A longer block table keeps the written prefix, less the masks and the last known row."""
    model.cache = layout(2)
    drafting = session(model, MASK)
    _ = propose(drafting, model, request("a", (1, 2), ((3, 4),), 2))
    _ = propose(drafting, model, request("a", (1, 2, 0), ((3, 4, 5),), 2))
    row = model.calls[0][0]
    assert (row.past, row.blocks) == (2, [(3, 4, 5)])


@pytest.mark.parametrize("reset", [False, True], ids=["retire", "reset"])
def test_rebuilds_a_forgotten_prefix(model: Model, reset: bool) -> None:
    """A recycled request ID cannot reuse the prefix of its previous owner."""
    drafting = session(model)
    _ = propose(drafting, model, request("a", (1, 2, 3), ((7,),), 1))
    if reset:
        drafting.reset()
    else:
        drafting.retire("a")
    _ = propose(drafting, model, request("a", (3, 2, 1, 0), ((8,),), 1))
    row = model.calls[0][0]
    assert (row.past, row.blocks) == (0, [(8,)])


def test_rebuilds_the_prefix_after_a_failed_call(model: Model) -> None:
    drafting = session(model)
    _ = propose(drafting, model, request("a", (1, 2, 3), ((7,),), 1))
    model.fails = True
    with pytest.raises(RuntimeError, match="draft forward failed"):
        _ = propose(drafting, model, request("a", (1, 2, 3, 0), ((7,),), 1))
    model.fails = False
    _ = propose(drafting, model, request("a", (1, 2, 3, 0, 1), ((7,),), 1))
    assert model.calls[0][0].past == 0


def test_refuses_another_cache(model: Model) -> None:
    """A model whose cache differs from the session's cannot write into it."""
    drafting = session(model)
    model.cache = layout(32)
    with pytest.raises(ValueError, match="cache layout differs"):
        _ = propose(drafting, model, request("a", (1,), ((3,),), 1))
    assert model.calls == []


@pytest.mark.parametrize(
    ("tokens", "drafts", "reason"),
    [((1,), -1, "count must be nonnegative"), ((), 1, "at least one known token")],
    ids=["negative-count", "empty-tokens"],
)
def test_refuses_an_invalid_request(tokens: tuple[int, ...], drafts: int, reason: str) -> None:
    """A malformed request is refused before the session plans a call."""
    with pytest.raises(ValueError, match=reason):
        _ = request("a", tokens, ((0,),), drafts)


def test_refuses_a_malformed_batch(model: Model) -> None:
    """A repeated request, or tables of another number of caches, reach no call."""
    drafting = session(model)
    once = request("a", (1, 2), ((3,),), 1)
    with pytest.raises(ValueError, match="each sequence at most once"):
        _ = propose(drafting, model, once, once)
    with pytest.raises(ValueError, match="got 2 request tables for 1 draft caches"):
        _ = propose(drafting, model, request("a", (1, 2), ((3,), (4,)), 1))
    assert model.calls == []


def test_refuses_recurrent_state(model: Model) -> None:
    model.cache.append(engine.decoder.cache.Spec.Recurrent([1], 64))
    with pytest.raises(ValueError, match="requires paged attention caches"):
        _ = session(model)


def test_skips_the_model_without_drafts(model: Model) -> None:
    assert propose(session(model), model, request("a", (1,), ((0,),), 0)) == [[]]
    assert model.calls == []


def test_clips_drafts_to_the_window_and_every_cache(model: Model) -> None:
    """The last draft takes no cache slot, so a request drafts one past its room."""
    model.window = 5
    assert len(propose(session(model), model, request("a", (1, 2, 3, 0), ((0,),), 3))[0]) == 2
    model.window, model.cache = 2048, layout(16, 8)
    five = request("a", (1, 2, 3, 0, 1), ((10, 11), (20,)), 6)
    assert len(propose(session(model), model, five)[0]) == 4


def test_keeps_each_call_within_prompt_slots(model: Model) -> None:
    """More multi-row requests than prompt slots take more calls, not a refused one."""
    model.rows, model.prompt_slots = 64, 8
    requests = [request(str(index), (1, 2, 0), ((index,),), 2) for index in range(9)]
    drafts = propose(session(model, MASK), model, *requests)
    assert [len(tokens) for tokens in drafts] == [2] * 9
    assert len(model.calls) == 2


@pytest.mark.parametrize("mask", [None, MASK], ids=["sequential", "parallel"])
def test_writes_a_shared_block_once_a_call(model: Model, mask: int | None) -> None:
    """Requests that share a prefix block write it in separate calls; another joins the first."""
    model.rows = 64
    prompt = (*(1, 2, 0, 1) * 4, 1)
    tables = {"first": (5, 6), "second": (5, 7), "other": (8, 9)}
    requests = [request(name, prompt, (table,), 2) for name, table in tables.items()]
    assert all(len(drafts) == 2 for drafts in propose(session(model, mask), model, *requests))
    written = [[row.blocks[0] for row in call] for call in model.calls[:2]]
    assert written == [[(5, 6), (8, 9)], [(5, 7)]]


@pytest.mark.usefixtures("model")
@pytest.mark.parametrize("token", [-1, VOCABULARY])
def test_refuses_an_id_outside_the_vocabulary(token: int) -> None:
    """The engine embeds an ID unread, so none outside the vocabulary reaches it."""
    with pytest.raises(ValueError, match="vocabulary of 5 tokens"):
        _ = step.upload([0, token], VOCABULARY, NPU)


def test_requires_matching_blocks_and_context() -> None:
    def limits(*block_sizes: int, window: int = 2048) -> engine.decoder.Spec:
        model = Model(window=window, cache=layout(*block_sizes))
        return cast(engine.decoder.Spec, cast(object, model))

    target = limits(16, 32)
    validate_draft_decoder(target, limits(16, 32), 2048)
    with pytest.raises(ValueError, match="block sizes differ"):
        validate_draft_decoder(target, limits(16, 16), 2048)
    with pytest.raises(ValueError, match="shorter than required context"):
        validate_draft_decoder(target, limits(16, 32, window=1024), 2048)
