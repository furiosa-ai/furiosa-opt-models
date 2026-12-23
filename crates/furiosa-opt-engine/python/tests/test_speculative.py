"""Framework-neutral draft compatibility and cache sizing contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from threading import Event, Thread
from types import SimpleNamespace
from typing import Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import furiosa_opt_engine as engine
import furiosa_opt_engine.speculative as engine_speculative
from furiosa_opt_engine.speculative import (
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
class Tensor:
    """Host stand-in for engine token tensors; it has no device or kernel behavior."""

    values: tuple[int, ...]

    @staticmethod
    def from_dlpack(value: NDArray[np.int32]) -> Tensor:
        return Tensor(tuple(int(cast(np.int32, item)) for item in value))

    def to_hbm(self, _device: object) -> Tensor:
        return self

    def to_host(self) -> Tensor:
        return self

    def numpy(self) -> NDArray[np.int32]:
        return np.asarray(self.values, dtype=np.int32)

    def __getitem__(self, rows: slice) -> Tensor:
        return Tensor(self.values[rows])


@dataclass(frozen=True, slots=True)
class Request:
    """A request recorded by the host stand-in decoder."""

    rows: Sequence[Sequence[int]]
    cached: int
    tokens: Tensor
    keep: engine.decoder.Keep | range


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
    calls: list[list[Request]] = field(default_factory=list)

    def forward(self, weights: object, cache: Cache, requests: Sequence[Request]) -> Tensor:
        assert weights is WEIGHTS, "a call runs with the weights the session was given"
        assert sum(len(request.tokens.values) for request in requests) <= self.rows
        prompts = sum(len(request.tokens.values) > 1 for request in requests)
        assert self.prompt_slots is None or prompts <= self.prompt_slots, prompts
        written: set[tuple[int, int]] = set()
        for request in requests:
            for group, (table, pool) in enumerate(zip(request.rows, self.cache.pools, strict=True)):
                assert all(0 <= block < cache.blocks for block in table), table
                for position in range(request.cached, request.cached + len(request.tokens.values)):
                    slot = (group, table[position // pool.block] * pool.block)
                    slot = (group, slot[1] + position % pool.block)
                    assert slot not in written, "two appended positions share a cache slot"
                    written.add(slot)
        # A session passes views of its block tables; record the tables as this call reads them.
        self.calls.append(
            [replace(request, rows=tuple(map(tuple, request.rows))) for request in requests]
        )
        kept = 0
        for request in requests:
            match request.keep:
                case range():
                    kept += len(request.keep)
                case engine.decoder.Keep.ALL:
                    kept += len(request.tokens.values)
                case engine.decoder.Keep.LAST:
                    kept += 1
                case engine.decoder.Keep.NONE:
                    pass
        return Tensor((0,) * kept)


BLOCKS = 32

# The weights a session's calls borrow; the recorder checks each call receives them.
WEIGHTS = cast("engine.Weights", cast(object, SimpleNamespace()))


def decoder_of(model: Model) -> engine.Decoder:
    """The recorder as the decoder a session proposes with."""
    return cast(engine.Decoder, cast(object, model))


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
        HostTensor=Tensor,
        decoder=SimpleNamespace(
            Request=Request,
            Cache=Cache,
            Kind=engine.decoder.Kind,
            Keep=engine.decoder.Keep,
            Output=engine.decoder.Output,
        ),
    )
    monkeypatch.setattr(engine_speculative, "engine", fake)
    return Model()


def decoder_view(
    model: Model, forward: Callable[[object, Cache, Sequence[Request]], Tensor]
) -> engine.Decoder:
    """Expose a host decoder with a replaceable forward callable."""
    return cast(
        engine.Decoder,
        cast(
            object,
            SimpleNamespace(
                window=model.window,
                rows=model.rows,
                output=model.output,
                prompt_slots=model.prompt_slots,
                cache=model.cache,
                forward=forward,
            ),
        ),
    )


def decoder(block_sizes: tuple[int, ...], window: int = 2048) -> engine.Decoder:
    """A token decoder exposing cache metadata without loading a device model."""
    return cast(
        engine.Decoder,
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


def cache_spec() -> engine.decoder.CacheSpec:
    """Two cache groups with five total layer pages per shared request block."""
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
            ),
        ),
    )


class _Waitable(Protocol):
    def wait(self) -> None: ...


def observe_job_wait(job: _Waitable, monkeypatch: pytest.MonkeyPatch) -> Event:
    """Signal when lifecycle draining reaches a job's test-observed wait."""
    waiting = Event()
    wait = job.wait

    def observed_wait() -> None:
        waiting.set()
        wait()

    monkeypatch.setattr(job, "wait", observed_wait)
    return waiting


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


def test_draft_request_does_not_copy_block_tables_eagerly() -> None:
    blocks = [[3, 4]]
    request = DraftRequest("sequence", (1,), 0, blocks, 1)

    blocks[0][0] = 9
    assert request.blocks[0][0] == 9


def test_session_rebuilds_prefix_after_block_table_change(model: Model) -> None:
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        5,
    )
    first = DraftRequest("sequence", (1, 2, 3), 0, ((3, 4),), 1)
    changed = DraftRequest("sequence", (1, 2, 3, 0), 3, ((8, 9),), 1)

    _ = session.propose(decoder_of(model), WEIGHTS, (first,))
    model.calls.clear()
    session.retire("sequence")
    _ = session.propose(decoder_of(model), WEIGHTS, (changed,))

    request = model.calls[0][0]
    assert request.cached == 0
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

    _ = session.propose(decoder_of(model), WEIGHTS, (first,))
    model.calls.clear()
    _ = session.propose(decoder_of(model), WEIGHTS, (appended,))

    assert model.calls[0][0].cached == 2
    assert tuple(tuple(group) for group in model.calls[0][0].rows) == ((3, 4),)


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

    _ = session.propose(decoder_of(model), WEIGHTS, (first,))
    if reset:
        session.reset()
    else:
        session.retire("reused")
    model.calls.clear()
    _ = session.propose(decoder_of(model), WEIGHTS, (replacement,))

    assert model.calls[0][0].cached == 0
    assert tuple(tuple(group) for group in model.calls[0][0].rows) == ((7, 8),)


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

    _ = session.propose(decoder_of(model), WEIGHTS, (first,))

    assert model.calls[0][0].cached == 0
    model.calls.clear()

    next_step = DraftRequest("sequence", (1, 2, 3, 0), 3, ((3, 4),), 2)
    _ = session.propose(decoder_of(model), WEIGHTS, (next_step,))

    assert model.calls[0][0].cached == 3
    model.calls.clear()

    limited = DraftRequest("sequence", (1, 2, 3, 0), 0, ((3, 4),), 2)
    _ = session.propose(decoder_of(model), WEIGHTS, (limited,))

    assert model.calls[0][0].cached == 0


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
    _ = session.propose(decoder_of(model), WEIGHTS, (first,))
    model.calls.clear()

    def fail_after_cache_write(*_args: object) -> None:
        raise RuntimeError("draft forward failed")

    with monkeypatch.context() as patch:
        patch.setattr(session, "_draft_sequential", fail_after_cache_write)
        interrupted = DraftRequest("sequence", (1, 2, 3, 0), 3, ((3, 4),), 2)
        with pytest.raises(RuntimeError, match="draft forward failed"):
            _ = session.propose(decoder_of(model), WEIGHTS, (interrupted,))

    model.calls.clear()
    retry = DraftRequest("sequence", (1, 2, 3, 0, 1), 4, ((3, 4),), 1)
    _ = session.propose(decoder_of(model), WEIGHTS, (retry,))

    assert model.calls[0][0].cached == 0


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
        _ = session.propose(decoder_of(model), WEIGHTS, (request,))
    assert model.calls == []


def test_zero_drafts_skip_the_decoder(model: Model) -> None:
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
    )
    request = DraftRequest("sequence", (1,), 0, ((0,),), 0)

    assert session.propose(decoder_of(model), WEIGHTS, (request,)) == ((),)
    assert model.calls == []


def test_session_refuses_recurrent_cache_groups(model: Model) -> None:
    model.cache = SimpleNamespace(
        pools=[SimpleNamespace(block=16)],
        groups=[SimpleNamespace(pool=0, kind=engine.decoder.Kind.State())],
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

    assert len(session.propose(decoder_of(model), WEIGHTS, (request,))[0]) == 2


def test_session_clips_drafts_to_every_cache_group_capacity(model: Model) -> None:
    model.cache = cache_layout((16, 8))
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        BLOCKS,
        4,
    )
    request = DraftRequest("sequence", (1, 2, 3, 0, 1), 0, ((10, 11), (20,)), 6)

    assert len(session.propose(decoder_of(model), WEIGHTS, (request,))[0]) == 4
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
                engine.Decoder,
                cast(
                    object,
                    SimpleNamespace(
                        output=engine.decoder.Output.TOKENS,
                        window=2048,
                        cache=SimpleNamespace(
                            pools=[SimpleNamespace(block=16)],
                            groups=[SimpleNamespace(pool=0, kind=engine.decoder.Kind.State())],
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

    assert all(len(drafts) == 2 for drafts in session.propose(decoder_of(model), WEIGHTS, requests))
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

    assert all(len(drafts) == 2 for drafts in session.propose(decoder_of(model), WEIGHTS, requests))
    assert [request.rows for request in model.calls[0]] == [((5, 6),), ((8, 9),)]
    assert [request.rows for request in model.calls[1]] == [((5, 7),)]


def test_cache_sizing_accounts_for_all_groups_and_i32_offsets() -> None:
    cache = cache_spec()

    assert cache_blocks_for_memory(900, cache) == 28
    assert cache_blocks_for_memory(2**40, cache) == 2**31 // 8
    assert draft_blocks_for_shared_budget(100, 16, cache) == 33


def test_memory_budget_respects_headroom_and_workspace() -> None:
    assert cache_memory_budget(101, 101, 0.8) == 80
    assert cache_memory_budget(101, 101, 0.8, workspace=10) == 70

    for available, capacity, workspace in [(-1, 100, 0), (100, -1, 0), (100, 100, -1)]:
        with pytest.raises(ValueError, match="must be nonnegative"):
            _ = cache_memory_budget(available, capacity, 0.8, workspace=workspace)


def test_draft_job_wait_blocks_on_its_public_future_result() -> None:
    """A job wait stays blocked until its underlying public result is released."""

    class BlockingFuture:
        entered: Event
        release: Event

        def __init__(self) -> None:
            self.entered, self.release = Event(), Event()

        def result(self) -> tuple[tuple[int, ...], ...]:
            self.entered.set()
            assert self.release.wait(5)
            return ((7,),)

    controlled_future = BlockingFuture()
    future = cast(Future[tuple[tuple[int, ...], ...]], cast(object, controlled_future))
    session = cast(engine_speculative.DraftSession[str], cast(object, None))
    job = engine_speculative.DraftJob[str](
        session,
        future,
        (DraftRequest("sequence", (1,), 0, ((3,),), 1),),
        (object(),),
    )
    finished = Event()
    errors: list[BaseException] = []

    def wait_for_job() -> None:
        try:
            job.wait()
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    thread = Thread(target=wait_for_job)
    thread.start()
    try:
        assert controlled_future.entered.wait(5)
        assert not finished.is_set()
    finally:
        controlled_future.release.set()
        thread.join(5)

    assert not thread.is_alive()
    assert not errors
    assert finished.is_set()


def test_verifies_an_independent_request_while_draft_is_in_flight(model: Model) -> None:
    """A's verification overlaps B's draft, and B reads a snapshot of its ready tokens."""
    forward = model.forward

    entered, release, finished = Event(), Event(), Event()

    def blocked_forward(weights: object, cache: Cache, requests: Sequence[Request]) -> Tensor:
        entered.set()
        assert release.wait(5)
        _ = forward(weights, cache, requests)
        result = Tensor(tuple(request.tokens.values[0] for request in requests))
        finished.set()
        return result

    draft = decoder_view(model, blocked_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    tokens = [1]
    requests = (
        DraftRequest("B", tokens, 0, ((3, 4),), 1),
        DraftRequest("C", (2,), 0, ((5, 6),), 1),
    )
    verified = Event()
    target_model = Model()
    target_cache = Cache(target_model.cache, None, 8)
    target_output: list[tuple[int, ...]] = []
    job = session.propose_async(draft, WEIGHTS, requests)
    assert entered.wait(5)
    assert not finished.is_set()

    def verify_target_a() -> None:
        output = target_model.forward(
            WEIGHTS, target_cache, (Request(((1,),), 0, Tensor((3,)), range(0, 1)),)
        )
        target_output.append(output.values)
        verified.set()

    target = Thread(target=verify_target_a)
    target.start()
    assert verified.wait(5)
    assert not finished.is_set()
    tokens[0] = 3
    changed = DraftRequest("B", tuple(tokens), 0, ((3, 4),), 1)
    assert not job.matches(changed)
    release.set()
    target.join(5)
    proposals = job.result()

    assert not target.is_alive()
    assert target_output == [(0,)]
    assert proposals == ((1,), (2,))
    assert [request.tokens.values for request in model.calls[0]] == [(1,), (2,)]
    session.close()


def test_retiring_a_request_cancels_its_result_and_drains_cache_writes(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retired request returns no draft and its pages are safe to release after draining."""
    forward = model.forward
    entered, release, retired = Event(), Event(), Event()

    def blocked_forward(weights: object, cache: Cache, requests: Sequence[Request]) -> Tensor:
        entered.set()
        assert release.wait(5)
        _ = forward(weights, cache, requests)
        return Tensor(tuple(request.tokens.values[0] for request in requests))

    draft = decoder_view(model, blocked_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    requests = (
        DraftRequest("B", (1,), 0, ((3, 4),), 1),
        DraftRequest("C", (2,), 0, ((5, 6),), 1),
    )
    job = session.propose_async(draft, WEIGHTS, requests)
    assert entered.wait(5)
    waiting = observe_job_wait(job, monkeypatch)

    def retire_b() -> None:
        session.retire("B")
        retired.set()

    thread = Thread(target=retire_b)
    thread.start()
    try:
        assert waiting.wait(5)
        assert not retired.is_set()
    finally:
        release.set()
    assert retired.wait(5)
    thread.join(5)
    assert not thread.is_alive()
    proposals = job.result()

    assert proposals == ((), (2,))
    assert "B" not in session._held
    assert session._held["C"] == 1
    session.close()


@pytest.mark.parametrize("operation", ["reset", "close"])
def test_releasing_resources_waits_for_draft_writes(
    model: Model, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    entered, release, finished = Event(), Event(), Event()
    forward = model.forward

    def blocked_forward(weights: object, cache: Cache, requests: Sequence[Request]) -> Tensor:
        entered.set()
        assert release.wait(5)
        return forward(weights, cache, requests)

    draft = decoder_view(model, blocked_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    job = session.propose_async(draft, WEIGHTS, (DraftRequest("sequence", (1,), 0, ((3, 4),), 1),))
    assert entered.wait(5)
    waiting = observe_job_wait(job, monkeypatch)
    errors: list[BaseException] = []

    def release_resource() -> None:
        try:
            getattr(session, operation)()
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    thread = Thread(target=release_resource)
    thread.start()
    try:
        assert waiting.wait(5)
        assert not finished.is_set()
        assert tuple(session._pending) == (job,)
    finally:
        release.set()
    assert finished.wait(5)
    thread.join(5)
    assert not thread.is_alive()
    assert not errors
    assert not session._pending
    assert not session._held
    session.close()


def test_close_waits_for_draft_writes_and_rejects_later_submissions(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release, finished = Event(), Event(), Event()
    forward = model.forward

    def blocked_forward(weights: object, cache: Cache, requests: Sequence[Request]) -> Tensor:
        entered.set()
        assert release.wait(5)
        return forward(weights, cache, requests)

    draft = decoder_view(model, blocked_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    job = session.propose_async(draft, WEIGHTS, (DraftRequest("sequence", (1,), 0, ((3, 4),), 1),))
    assert entered.wait(5)
    waiting = observe_job_wait(job, monkeypatch)
    errors: list[BaseException] = []

    def close() -> None:
        try:
            session.close()
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    thread = Thread(target=close)
    thread.start()
    try:
        assert waiting.wait(5)
        assert not finished.is_set()
        assert tuple(session._pending) == (job,)
    finally:
        release.set()

    assert finished.wait(5)
    thread.join(5)
    assert not thread.is_alive()
    assert not errors
    assert session._closed
    assert session._executor is None
    assert not session._pending
    assert job.result() == ((),)
    with pytest.raises(RuntimeError, match="draft session is closed"):
        session.propose_async(draft, WEIGHTS, (DraftRequest("sequence", (1,), 0, ((3, 4),), 1),))


def test_interrupted_drain_keeps_running_job_registered(
    model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted wait must leave an in-flight cache write visible to later lifecycle calls."""
    forward = model.forward

    entered, release = Event(), Event()

    def blocked_forward(weights: object, cache: Cache, requests: Sequence[Request]) -> Tensor:
        entered.set()
        assert release.wait(5)
        return forward(weights, cache, requests)

    draft = decoder_view(model, blocked_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    job = session.propose_async(draft, WEIGHTS, (DraftRequest("B", (1,), 0, ((3, 4),), 1),))
    assert entered.wait(5)
    generation = session._generation["B"]
    with pytest.raises(RuntimeError, match="cannot discard an unfinished draft job"):
        session._discard(job, RuntimeError("unfinished"))
    with pytest.raises(RuntimeError, match="cannot collect an unfinished draft job"):
        session._collect(job, ())
    assert tuple(session._pending) == (job,)

    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(job._future, "result", interrupt)
        with pytest.raises(KeyboardInterrupt):
            session.close()

    assert tuple(session._pending) == (job,)
    assert session._generation["B"] is generation
    assert not session._closed
    release.set()
    session.synchronize()
    assert not session._pending
    assert job.result() == ((0,),)
    session.close()


def test_async_snapshots_read_only_new_token_suffixes(model: Model) -> None:
    """A sequence snapshot copies its prefix once and later reads only the new suffix."""

    class CountingTokens:
        def __init__(self, values: Sequence[int]) -> None:
            self.values = tuple(values)
            self.reads: list[int] = []

        def __len__(self) -> int:
            return len(self.values)

        def __getitem__(self, position: int) -> int:
            self.reads.append(position)
            return self.values[position]

    forward = model.forward
    entered, release = Event(), Event()

    def blocked_forward(weights: object, cache: Cache, requests: Sequence[Request]) -> Tensor:
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        return forward(weights, cache, requests)

    draft = decoder_view(model, blocked_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    first_tokens = CountingTokens((1, 2))
    first = session.propose_async(
        draft, WEIGHTS, (DraftRequest("sequence", first_tokens, 1, ((3, 4),), 1),)
    )
    assert entered.wait(5)
    assert first_tokens.reads == [0, 1]

    next_tokens = CountingTokens((1, 2, 3))
    second = session.propose_async(
        draft, WEIGHTS, (DraftRequest("sequence", next_tokens, 2, ((3, 4),), 1),)
    )
    assert next_tokens.reads == [1, 2]

    release.set()
    assert first.result() == ((0,),)
    assert second.result() == ((0,),)
    session.close()


def test_retire_surfaces_completed_draft_failure_after_cleanup(model: Model) -> None:
    """Lifecycle drain reports a model failure after forgetting the retired sequence."""
    entered = Event()
    synchronized: list[bool] = []

    def fail_forward(_weights: object, _cache: Cache, _requests: Sequence[Request]) -> Tensor:
        entered.set()
        raise RuntimeError("draft device failed")

    draft = decoder_view(model, fail_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(
            engine.Device,
            cast(object, SimpleNamespace(synchronize=lambda: synchronized.append(True))),
        ),
        8,
        4,
    )
    _ = session.propose_async(draft, WEIGHTS, (DraftRequest("sequence", (1,), 0, ((3, 4),), 1),))
    assert entered.wait(5)

    with pytest.raises(RuntimeError, match="draft device failed"):
        session.retire("sequence")

    assert not session._pending
    assert "sequence" not in session._generation
    assert "sequence" not in session._held
    assert "sequence" not in session._prefetched
    assert synchronized == [True]
    session.close()


def test_synchronize_clears_failed_prefetches_for_retry(model: Model) -> None:
    entered = Event()
    synchronized: list[bool] = []
    fail_forward = True
    forward = model.forward

    def maybe_fail(weights: object, cache: Cache, requests: Sequence[Request]) -> Tensor:
        nonlocal fail_forward
        if fail_forward:
            entered.set()
            raise RuntimeError("draft device failed")
        return forward(weights, cache, requests)

    requests = (
        DraftRequest("A", (1,), 0, ((3, 4),), 1),
        DraftRequest("B", (2,), 0, ((5, 6),), 1),
    )
    draft = decoder_view(model, maybe_fail)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(
            engine.Device,
            cast(object, SimpleNamespace(synchronize=lambda: synchronized.append(True))),
        ),
        8,
        4,
    )
    job = session.propose_async(draft, WEIGHTS, requests)
    assert entered.wait(5)

    with pytest.raises(RuntimeError, match="draft device failed"):
        job.wait()

    assert synchronized == []
    assert tuple(session._pending) == (job,)
    with pytest.raises(RuntimeError, match="draft device failed"):
        session.synchronize()

    assert synchronized == [True]
    assert not session._prefetched
    fail_forward = False
    assert session.propose(draft, WEIGHTS, requests) == ((0,), (0,))
    with pytest.raises(RuntimeError, match="draft device failed"):
        job.result()
    assert synchronized == [True]
    session.close()


@pytest.mark.parametrize("operation", ["reset", "close"])
def test_resource_release_surfaces_worker_failure_after_cleanup(
    model: Model, operation: str
) -> None:
    entered = Event()
    synchronized: list[bool] = []

    def fail_forward(_weights: object, _cache: Cache, _requests: Sequence[Request]) -> Tensor:
        entered.set()
        raise RuntimeError("draft device failed")

    draft = decoder_view(model, fail_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(
            engine.Device,
            cast(object, SimpleNamespace(synchronize=lambda: synchronized.append(True))),
        ),
        8,
        4,
    )
    _ = session.propose_async(draft, WEIGHTS, (DraftRequest("sequence", (1,), 0, ((3, 4),), 1),))
    assert entered.wait(5)

    with pytest.raises(RuntimeError, match="draft device failed"):
        getattr(session, operation)()

    assert synchronized == [True]
    assert not session._pending
    assert not session._prefetched
    assert not session._held
    session.close()


def test_failed_job_result_synchronizes_before_discard(model: Model) -> None:
    entered = Event()
    synchronized: list[bool] = []

    def fail_forward(_weights: object, _cache: Cache, _requests: Sequence[Request]) -> Tensor:
        entered.set()
        raise RuntimeError("draft device failed")

    draft = decoder_view(model, fail_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(
            engine.Device,
            cast(object, SimpleNamespace(synchronize=lambda: synchronized.append(True))),
        ),
        8,
        4,
    )
    job = session.propose_async(draft, WEIGHTS, (DraftRequest("sequence", (1,), 0, ((3, 4),), 1),))
    assert entered.wait(5)

    with pytest.raises(RuntimeError, match="draft device failed"):
        job.result()

    assert synchronized == [True]
    assert not session._pending
    assert not session._prefetched
    session.close()


def test_resource_release_keeps_state_if_device_sync_fails(model: Model) -> None:
    entered = Event()
    fail_sync = True
    synchronized: list[bool] = []

    def fail_forward(_weights: object, _cache: Cache, _requests: Sequence[Request]) -> Tensor:
        entered.set()
        raise RuntimeError("draft forward failed")

    def synchronize() -> None:
        nonlocal fail_sync
        synchronized.append(True)
        if fail_sync:
            raise RuntimeError("device sync failed")

    draft = decoder_view(model, fail_forward)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, SimpleNamespace(synchronize=synchronize))),
        8,
        4,
    )
    job = session.propose_async(draft, WEIGHTS, (DraftRequest("sequence", (1,), 0, ((3, 4),), 1),))
    assert entered.wait(5)

    with pytest.raises(BaseExceptionGroup) as caught:
        session.reset()

    assert {str(error) for error in caught.value.exceptions} == {
        "draft forward failed",
        "device sync failed",
    }
    assert tuple(session._pending) == (job,)
    assert "sequence" in session._generation
    assert synchronized == [True]

    fail_sync = False
    with pytest.raises(RuntimeError, match="draft forward failed"):
        session.reset()
    assert not session._pending
    assert synchronized == [True, True]
    session.close()


def test_retain_releases_history_without_a_cached_prefix(model: Model) -> None:
    draft = decoder_of(model)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    job = session.propose_async(draft, WEIGHTS, (DraftRequest("retired", (1,), 0, ((3, 4),), 0),))

    session.retain(())

    assert "retired" not in session._token_history
    assert job.result() == ((),)
    session.close()


def test_with_accepted_requires_a_fully_reusable_known_prefix() -> None:
    request = DraftRequest("partial", (1, 2), 0, ((3, 4),), 1)

    with pytest.raises(ValueError, match="full known prefix"):
        _ = request.with_accepted((3,))


def test_accepted_suffix_keeps_its_captured_prefix_boundary() -> None:
    class MutableTokens:
        def __init__(self) -> None:
            self.values = [1, 2]

        def __len__(self) -> int:
            return len(self.values)

        def __getitem__(self, position: int) -> int:
            return self.values[position]

    tokens = MutableTokens()
    request = DraftRequest("request", tokens, 1, ((3, 4),), 1)
    appended = request.with_accepted((3,))
    tokens.values.append(4)

    assert tuple(appended.tokens[position] for position in range(len(appended.tokens))) == (
        1,
        2,
        3,
    )


def test_retire_resets_an_in_place_prefix_replacement(model: Model) -> None:
    draft = decoder_of(model)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    original = DraftRequest("request", (1, 2, 3), 2, ((3, 4),), 1)
    changed = DraftRequest("request", (0, 2, 3), 2, ((3, 4),), 1)

    assert session.propose_async(draft, WEIGHTS, (original,)).result() == ((0,),)
    session.retire("request")
    assert session.propose_async(draft, WEIGHTS, (changed,)).result() == ((0,),)

    assert [request.tokens.values for call in model.calls for request in call] == [
        (1, 2, 3),
        (0, 2, 3),
    ]
    session.close()


def test_invalidate_token_snapshot_reuses_only_the_target_reusable_prefix(model: Model) -> None:
    draft = decoder_of(model)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        16,
    )
    original = DraftRequest("request", (1, 2, 3, 4), 3, ((3, 4),), 1)
    changed = DraftRequest("request", (1, 2, 9, 4), 2, ((3, 4),), 1)

    assert session.propose_async(draft, WEIGHTS, (original,)).result() == ((0,),)
    session.invalidate_tokens("request")
    model.calls.clear()
    assert session.propose_async(draft, WEIGHTS, (changed,)).result() == ((0,),)

    assert model.calls[0][0].cached == 2
    assert model.calls[0][0].tokens.values == (9, 4)
    assert tuple(session._token_history["request"]) == changed.tokens
    session.close()


@pytest.mark.parametrize("rewrite", ["tokens", "blocks"])
def test_equal_length_rewrite_discards_stale_prefetch(model: Model, rewrite: str) -> None:
    def oracle(request: Request) -> int:
        if rewrite == "tokens":
            return int(request.tokens.values[1])
        return int(request.rows[0][1])

    def forward(_weights: object, _cache: Cache, requests: Sequence[Request]) -> Tensor:
        model.calls.append(list(requests))
        return Tensor(tuple(oracle(request) for request in requests))

    candidate = decoder_view(model, forward)
    draft = candidate
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    original = DraftRequest("request", (1, 2, 3), 0, ((3, 4, 5),), 1)
    if rewrite == "tokens":
        changed = DraftRequest("request", (1, 3, 3), 0, ((3, 4, 5),), 1)

        def invalidate() -> None:
            session.invalidate_tokens("request")

        expected = 3
    else:
        changed = DraftRequest("request", (1, 2, 3), 0, ((3, 99, 5),), 1)

        def invalidate() -> None:
            session.retire("request")

        expected = 99

    try:
        job = session.propose_async(draft, WEIGHTS, (original,))
        job.wait()
        assert job.matches(original)
        assert model.calls[0][0].tokens.values == original.tokens

        invalidate()

        assert not job.matches(changed)
        assert session.propose(draft, WEIGHTS, (changed,)) == ((expected,),)
        assert model.calls[1][0].tokens.values == changed.tokens
        assert model.calls[1][0].rows[0][1] == changed.blocks[0][1]
    finally:
        session.close()


def test_synchronous_propose_skips_prefetch_lookup_when_no_job_exists(model: Model) -> None:
    class NoLookup(dict[str, object]):
        def get(self, *_args: object, **_kwargs: object) -> object:
            raise AssertionError("the synchronous path looked for prefetched work")

    draft = decoder_of(model)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        4,
    )
    session._prefetched = NoLookup()  # type: ignore[assignment]

    try:
        request = DraftRequest("request", (1, 2), 1, ((3, 4),), 1)
        assert session.propose(draft, WEIGHTS, (request,)) == ((0,),)
    finally:
        session.close()


def test_block_table_growth_reuses_the_common_cached_prefix(model: Model) -> None:
    class CountingBlocks:
        def __init__(self, values: Sequence[int]) -> None:
            self.values = tuple(values)
            self.reads: list[int] = []

        def __len__(self) -> int:
            return len(self.values)

        def __getitem__(self, position: int) -> int:
            self.reads.append(position)
            return self.values[position]

        def __iter__(self) -> Iterator[int]:
            for position, value in enumerate(self.values):
                self.reads.append(position)
                yield value

    draft = decoder_of(model)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        8,
        32,
    )
    tokens = tuple(range(1, 17))
    original_blocks = CountingBlocks((3,))
    original = DraftRequest("request", tokens, 15, (original_blocks,), 1)
    assert original_blocks.reads == []

    job = session.propose_async(draft, WEIGHTS, (original,))
    history = session._token_history["request"]
    block_history = session._block_history["request"][0]
    assert original_blocks.reads == [0]
    assert job.result() == ((0,),)
    model.calls.clear()

    grown_blocks = CountingBlocks((3, 4))
    grown = DraftRequest("request", tokens, 15, (grown_blocks,), 1)
    next_job = session.propose_async(draft, WEIGHTS, (grown,))
    assert grown_blocks.reads == [0, 1]
    assert next_job.result() == ((0,),)

    assert model.calls[0][0].cached == 15
    assert session._held["request"] == 16
    assert session._token_history["request"] is history
    assert session._block_history["request"][0] is block_history
    session.close()


def test_unchanged_block_prefix_uses_only_boundary_page_reads(model: Model) -> None:
    class CountingBlocks:
        def __init__(self, values: Sequence[int]) -> None:
            self.values = tuple(values)
            self.reads: list[int] = []

        def __len__(self) -> int:
            return len(self.values)

        def __getitem__(self, position: int) -> int:
            self.reads.append(position)
            return self.values[position]

        def __iter__(self) -> Iterator[int]:
            for position, value in enumerate(self.values):
                self.reads.append(position)
                yield value

    model.rows = 2048
    blocks = CountingBlocks(range(128))
    tokens = tuple(range(1600))
    request = DraftRequest("sequence", tokens, len(tokens) - 1, (blocks,), 1)
    draft = decoder_of(model)
    session = engine_speculative.DraftSession[str](
        cast(engine.decoder.CacheSpec, model.cache),
        cast(engine.Device, cast(object, None)),
        128,
        1600,
    )
    assert session.propose_async(draft, WEIGHTS, (request,)).result() == ((0,),)

    blocks.reads.clear()
    assert session.propose_async(draft, WEIGHTS, (request,)).result() == ((0,),)

    assert len(blocks.reads) <= 2
    session.close()
