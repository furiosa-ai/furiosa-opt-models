"""Draft checkpoint fields used to select sequential or parallel standalone decoding."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from threading import Event, Thread
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest

# Plugin entry points load after SGLang startup; mirror that order for standalone test runs.
import sglang  # noqa: F401
import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

import furiosa_opt_engine as engine
import furiosa_opt_engine.speculative as engine_speculative
import furiosa_opt_sglang.speculative as speculative_module
from furiosa_opt_engine.speculative import DraftRequest, DraftSession
from furiosa_opt_sglang.platform import Refused
from furiosa_opt_sglang.speculative import Decoding, Speculative, Worker
from furiosa_opt_sglang.speculative.standalone import Config, Draft, mask_token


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


@pytest.mark.parametrize("room", [0, -1])
def test_decoding_requires_room_for_the_last_token(room: int) -> None:
    """A decode request must have room for its last known token before draft positions."""
    request = cast(
        "Req",
        cast(object, SimpleNamespace(rid="request", origin_input_ids=[1], output_ids=[])),
    )

    with pytest.raises(ValueError, match="decode room must include"):
        _ = Decoding.parse(request, cached=0, room=room, blocks=(0,))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dflash_config", {"mask_token_id": 7}),
        ("mask_token_id", 7),
        ("dspark_noise_token_id", 7),
        ("pard_token", 7),
        ("ptd_token_id", 7),
    ],
)
def test_reads_parallel_mask_token(field: str, value: object) -> None:
    """A recognized checkpoint mask selects parallel drafting."""
    config = Config.model_validate({"vocab_size": 10, field: value})

    assert mask_token(config) == 7


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {
                "dflash_config": {"mask_token_id": 4},
                "mask_token_id": 5,
                "pard_token": 6,
            },
            4,
        ),
        ({"mask_token_id": 5, "dspark_noise_token_id": 6}, 5),
        ({"dflash_config": {"mask_token_id": None}, "mask_token_id": 5}, 5),
    ],
)
def test_uses_first_present_mask_field(fields: dict[str, object], expected: int) -> None:
    """Mask aliases keep the same priority as vLLM's parallel-draft admission."""
    config = Config.model_validate({"vocab_size": 10, **fields})

    assert mask_token(config) == expected


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {
                "dspark_noise_token_id": 6,
                "pard_token": 7,
                "ptd_token_id": 8,
            },
            6,
        ),
        ({"pard_token": 7, "ptd_token_id": 8}, 7),
    ],
)
def test_keeps_priority_for_legacy_mask_aliases(fields: dict[str, object], expected: int) -> None:
    """Legacy mask aliases keep the vLLM priority when more than one is named."""
    config = Config.model_validate({"vocab_size": 10, **fields})

    assert mask_token(config) == expected


@pytest.mark.parametrize("value", [True, -1, 10, "7"])
def test_refuses_invalid_parallel_mask_token(value: object) -> None:
    """A named mask must be an integer token inside the draft vocabulary."""
    config = Config.model_validate({"vocab_size": 10, "pard_token": value})

    with pytest.raises(Refused, match="parallel drafting requires a mask token ID") as error:
        _ = mask_token(config)
    assert error.value.option == "speculative_draft_model_path"


def test_refuses_invalid_higher_priority_mask_field() -> None:
    """An invalid earlier alias must not fall through to a valid lower-priority alias."""
    config = Config.model_validate({"vocab_size": 10, "mask_token_id": 10, "pard_token": 7})

    with pytest.raises(Refused, match="parallel drafting requires a mask token ID"):
        _ = mask_token(config)


def test_keeps_sequential_drafting_without_a_mask() -> None:
    """A checkpoint without a mask field keeps standalone sequential drafting."""
    config = Config.model_validate({"vocab_size": 10})

    assert mask_token(config) is None


def test_translates_decodings_to_shared_draft_requests() -> None:
    """Adapt request IDs, token prefixes, block tables and lifecycle into the engine session."""

    class Session:
        retained: set[str]
        requests: tuple[DraftRequest[str], ...] = ()
        retired: set[str]
        resets: int

        def __init__(self) -> None:
            self.retained = set()
            self.retired = set()
            self.resets = 0

        def retain(self, sequences: Iterable[str]) -> None:
            self.retained = set(sequences)

        def propose(self, requests: tuple[DraftRequest[str], ...]) -> tuple[tuple[int, ...], ...]:
            self.requests = requests
            return ((31, 32), (41,))

        def retire(self, sequence: str) -> None:
            self.retired.add(sequence)

        def reset(self) -> None:
            self.resets += 1

    session = Session()
    draft = Draft.__new__(Draft)
    draft._session = cast(DraftSession[str], session)
    requests = (
        Decoding("first", (10, 11, 12), 2, (3, 4)),
        Decoding("second", (20,), 1, (7,)),
    )

    assert draft.propose(requests) == ((31, 32), (41,))
    assert session.retained == {"first", "second"}
    assert session.requests == (
        DraftRequest("first", (10, 11, 12), 2, ((3, 4),), 2),
        DraftRequest("second", (20,), 0, ((7,),), 1),
    )

    draft.forget({"first"})
    draft.reset()
    assert session.retired == {"first"}
    assert session.resets == 1


def test_speculative_worker_invalidates_draft_state_on_extend_and_reset() -> None:
    """SGLang extend and cache reset invalidate the proposer before request or row reuse."""

    class Proposer:
        forgotten: list[set[str]]
        resets: int

        def __init__(self) -> None:
            self.forgotten = []
            self.resets = 0

        def forget(self, requests: set[str]) -> None:
            self.forgotten.append(requests)

        def reset(self) -> None:
            self.resets += 1

    proposer = Proposer()
    worker = Worker.__new__(Worker)
    worker.speculative = cast(
        Speculative, cast(object, SimpleNamespace(width=1, proposer=proposer))
    )
    result = SimpleNamespace(next_token_ids=torch.tensor([5, 7], dtype=torch.int64))

    class TargetWorker:
        def forward_batch_generation(self, _batch: object) -> SimpleNamespace:
            return result

    object.__setattr__(worker, "_target_worker", TargetWorker())
    batch = cast(
        ScheduleBatch,
        cast(
            object,
            SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                reqs=[SimpleNamespace(rid="reused"), SimpleNamespace(rid="other")],
                seq_lens=torch.tensor([4, 6]),
            ),
        ),
    )

    _ = worker.forward_batch_generation(batch)
    worker.clear_cache_pool()

    assert proposer.forgotten == [{"reused", "other"}]
    assert proposer.resets == 1


def test_forget_attempts_every_request_after_a_retire_error() -> None:
    attempted: list[str] = []

    def retire(rid: str) -> None:
        attempted.append(rid)
        raise RuntimeError(f"failed to retire {rid}")

    draft = Draft.__new__(Draft)
    draft._session = cast(DraftSession[str], SimpleNamespace(retire=retire))

    with pytest.raises(BaseExceptionGroup) as caught:
        draft.forget({"first", "second"})

    assert set(attempted) == {"first", "second"}
    assert {str(error) for error in caught.value.exceptions} == {
        "failed to retire first",
        "failed to retire second",
    }


def test_extend_forgets_requests_before_rewriting_their_prefixes() -> None:
    events: list[tuple[str, object]] = []

    class Proposer:
        def forget(self, rids: set[str]) -> None:
            events.append(("forget", rids))

    requests = [SimpleNamespace(rid="A"), SimpleNamespace(rid="B")]
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=requests,
        seq_lens=torch.tensor([2, 3]),
    )
    target_result = SimpleNamespace(next_token_ids=torch.tensor([5, 9]))

    def target_forward(_batch: object) -> object:
        events.append(("target", None))
        return target_result

    worker = object.__new__(Worker)
    worker.speculative = SimpleNamespace(width=1, proposer=Proposer())
    worker._target_worker = SimpleNamespace(forward_batch_generation=target_forward)

    result = worker.forward_batch_generation(batch)

    assert events == [("forget", {"A", "B"}), ("target", None)]
    assert result.next_token_ids.tolist() == [5, 9]


def test_worker_serializes_colocated_drafts_after_target_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    target_completed = Event()

    class Session:
        def __init__(self) -> None:
            self.proposals = 0
            self.requests: list[tuple[DraftRequest[str], ...]] = []

        def retain(self, _sequences: set[str]) -> None:
            pass

        def propose(self, requests: tuple[DraftRequest[str], ...]) -> tuple[tuple[int, ...], ...]:
            self.proposals += 1
            if self.proposals > 1:
                assert target_completed.is_set()
            self.requests.append(requests)
            events.append("draft")
            return ((0,), (0,))

        def propose_async(self, _requests: object) -> None:
            pytest.fail("colocated drafting must not be prefetched during target calls")

        def synchronize(self) -> None:
            pass

    class Output:
        def __init__(self, values: Sequence[int]) -> None:
            self.values = tuple(values)

        def to_host(self) -> Output:
            return self

        def numpy(self) -> np.ndarray:
            return np.asarray(self.values, dtype=np.int64)

    target_device = SimpleNamespace(placement=object())
    proposer = Draft.__new__(Draft)
    proposer._decoder = SimpleNamespace(device=target_device)
    proposer._target_device = target_device
    proposer._session = Session()
    speculative = Speculative(16, 1, proposer, width=2)
    pool = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.tensor([[48] * 16, [80] * 16], dtype=torch.int64)
        )
    )
    runner = SimpleNamespace(speculative=speculative, selected=set())
    target_worker = SimpleNamespace(
        runner=runner,
        model_config=SimpleNamespace(context_len=16),
        model_runner=SimpleNamespace(),
    )
    worker = object.__new__(Worker)
    worker.speculative = speculative
    worker.pool = pool.req_to_token_pool
    worker._target_worker = target_worker
    worker.model_runner = target_worker.model_runner
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        reqs=[
            SimpleNamespace(
                rid=rid,
                origin_input_ids=[token, token + 1],
                output_ids=[],
                kv=SimpleNamespace(req_pool_idx=index),
            )
            for index, (rid, token) in enumerate((("A", 4), ("B", 8)))
        ],
        seq_lens=torch.tensor([1, 1]),
    )

    def forward(*_args: object, **_kwargs: object):
        for row, token in (((0, 0), 5), ((0, 1), 6), ((1, 0), 9), ((1, 1), 10)):
            events.append("target")
            yield [row], Output((token,))
        target_completed.set()

    monkeypatch.setattr(speculative_module.sequence, "forward", forward)

    first = worker.forward_batch_generation(batch)
    assert first.next_token_ids.tolist() == [5, 0, 9, 0]
    assert events == ["draft", "target", "target", "target", "target"]
    assert tuple(
        tuple(tuple(group) for group in request.blocks)
        for request in proposer._session.requests[-1]
    ) == (((3,),), ((5,),))

    events.clear()
    second = worker.forward_batch_generation(batch)
    assert second.next_token_ids.tolist() == [5, 0, 9, 0]
    assert events == ["draft", "target", "target", "target", "target"]


def test_drafts_one_ready_request_while_verifying_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SGLang adapter overlaps B's proposals with independent verification for A."""

    class Tensor:
        def __init__(self, values: Sequence[int]) -> None:
            self.values = tuple(int(value) for value in values)

        @staticmethod
        def from_dlpack(values: np.ndarray) -> Tensor:
            return Tensor(values)

        def to_hbm(self, _device: object) -> Tensor:
            return self

        def to_host(self) -> Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return np.asarray(self.values, dtype=np.int32)

        def __getitem__(self, rows: slice) -> Tensor:
            return Tensor(self.values[rows])

    class Cache:
        def __init__(self, spec: object, blocks: int) -> None:
            self.spec = spec
            self.blocks = blocks

    class Request:
        def __init__(
            self,
            rows: Sequence[Sequence[int]],
            cached: int,
            tokens: Tensor,
            keep: engine.decoder.Keep | range,
        ) -> None:
            self.rows = rows
            self.cached = cached
            self.tokens = tokens
            self.keep = keep

    class Model:
        def __init__(self) -> None:
            self.cache = SimpleNamespace(
                pools=[SimpleNamespace(block=16, bytes=8)],
                groups=[
                    SimpleNamespace(
                        pool=0,
                        kind=engine.decoder.Kind.Paged(),
                        layers=range(1),
                        window=None,
                    )
                ],
            )
            self.rows = 8
            self.window = 16
            self.output = engine.decoder.Output.TOKENS
            self.kv_cache = "bfloat16"
            self.calls: list[list[Request]] = []

        def forward(self, requests: Sequence[Request], _cache: Cache) -> Tensor:
            self.calls.append(list(requests))
            values: list[int] = []
            for request in requests:
                match request.keep:
                    case range() as rows:
                        values.extend(request.tokens.values[row] for row in rows)
                    case engine.decoder.Keep.ALL:
                        values.extend(request.tokens.values)
                    case engine.decoder.Keep.LAST:
                        values.append(request.tokens.values[-1])
                    case engine.decoder.Keep.NONE:
                        pass
            return Tensor(values)

    fake_engine = SimpleNamespace(
        HostTensor=Tensor,
        decoder=SimpleNamespace(
            Cache=Cache,
            Request=Request,
            Kind=engine.decoder.Kind,
            Keep=engine.decoder.Keep,
            Output=engine.decoder.Output,
        ),
    )
    monkeypatch.setattr(engine_speculative, "engine", fake_engine)
    model = Model()
    target_model, target_cache = Model(), Cache(model.cache, 8)
    forward = model.forward
    target_output: list[tuple[int, ...]] = []
    entered, release, finished, verified = Event(), Event(), Event(), Event()

    def blocked_forward(requests: Sequence[Request], cache: Cache) -> Tensor:
        entered.set()
        assert release.wait(5)
        result = forward(requests, cache)
        finished.set()
        return result

    model.forward = blocked_forward
    session = DraftSession[str](
        cast(engine.Decoder, cast(object, model)),
        cast(engine.Device, cast(object, None)),
        8,
        20,
    )
    draft = Draft.__new__(Draft)
    draft._session = session
    next_requests = (
        DraftRequest("B", (5, 7), 1, ((3, 4),), 1),
        DraftRequest("C", (9, 11), 1, ((5, 6),), 1),
    )

    try:
        draft.prefetch(next_requests)
        job = next(iter(session._pending))
        assert entered.wait(5)
        assert not finished.is_set()

        def verify_request_a() -> None:
            output = target_model.forward(
                (Request(((0,),), 0, Tensor((3, 4)), engine.decoder.Keep.LAST),),
                target_cache,
            )
            target_output.append(output.values)
            verified.set()

        target = Thread(target=verify_request_a)
        target.start()
        assert verified.wait(5)
        assert not finished.is_set()
        waiting, retired = observe_job_wait(job, monkeypatch), Event()

        def forget_b() -> None:
            draft.forget({"B"})
            retired.set()

        retirement = Thread(target=forget_b)
        retirement.start()
        assert waiting.wait(5)
        assert not retired.is_set()
        release.set()
        retirement.join(5)
        assert not retirement.is_alive()
        assert retired.is_set()
        assert "B" not in session._held
        proposals = draft.propose(
            (
                Decoding("B", (5, 7), 1, (3, 4)),
                Decoding("C", (9, 11), 1, (5, 6)),
            )
        )
        target.join(5)
        assert not target.is_alive()
        assert target_output == [(4,)]
        assert proposals == ((7,), (11,))
        assert [request.tokens.values for request in model.calls[0]] == [(5, 7), (9, 11)]
        assert [request.tokens.values for request in model.calls[1]] == [(5, 7)]
    finally:
        session.close()


def test_worker_overlaps_ready_draft_with_later_target_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SGLang worker submits after acceptance and advances the target before draft drain."""

    class Tensor:
        def __init__(self, values: Sequence[int]) -> None:
            self.values = tuple(int(value) for value in values)

        @staticmethod
        def from_dlpack(values: np.ndarray) -> Tensor:
            return Tensor(values)

        def to_hbm(self, _device: object) -> Tensor:
            return self

        def to_host(self) -> Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return np.asarray(self.values, dtype=np.int32)

        def __getitem__(self, rows: slice) -> Tensor:
            return Tensor(self.values[rows])

    class Cache:
        def __init__(self, spec: object, blocks: int) -> None:
            self.spec = spec
            self.blocks = blocks

    class Request:
        def __init__(
            self,
            rows: Sequence[Sequence[int]],
            cached: int,
            tokens: Tensor,
            keep: engine.decoder.Keep | range,
        ) -> None:
            self.rows = rows
            self.cached = cached
            self.tokens = tokens
            self.keep = keep

    class DraftModel:
        def __init__(self) -> None:
            self.cache = SimpleNamespace(
                pools=[SimpleNamespace(block=16, bytes=8)],
                groups=[
                    SimpleNamespace(
                        pool=0,
                        kind=engine.decoder.Kind.Paged(),
                        layers=range(1),
                        window=None,
                    )
                ],
            )
            self.rows = 8
            self.window = 32
            self.output = engine.decoder.Output.TOKENS
            self.kv_cache = "bfloat16"
            self.calls: list[list[Request]] = []

        def forward(self, requests: Sequence[Request], _cache: Cache) -> Tensor:
            self.calls.append(list(requests))
            count = sum(
                len(request.keep)
                if isinstance(request.keep, range)
                else int(request.keep in (engine.decoder.Keep.ALL, engine.decoder.Keep.LAST))
                for request in requests
            )
            return Tensor([0] * count)

    fake_engine = SimpleNamespace(
        HostTensor=Tensor,
        decoder=SimpleNamespace(
            Cache=Cache,
            Request=Request,
            Kind=engine.decoder.Kind,
            Keep=engine.decoder.Keep,
            Output=engine.decoder.Output,
        ),
    )
    monkeypatch.setattr(engine_speculative, "engine", fake_engine)
    entered, release, finished, target_progress = Event(), Event(), Event(), Event()
    draft_model = DraftModel()
    draft_forward = draft_model.forward

    def blocked_draft(requests: Sequence[Request], cache: Cache) -> Tensor:
        if requests[0].tokens.values[-1] == 5:
            entered.set()
            assert release.wait(5)
        result = draft_forward(requests, cache)
        if entered.is_set():
            finished.set()
        return result

    draft_model.forward = blocked_draft
    draft_device = SimpleNamespace(placement=object())
    target_device = SimpleNamespace(placement=object())
    session = DraftSession[str](
        cast(engine.Decoder, cast(object, draft_model)),
        cast(engine.Device, cast(object, draft_device)),
        8,
        16,
    )
    proposer = Draft.__new__(Draft)
    proposer._decoder = SimpleNamespace(device=draft_device)
    proposer._target_device = target_device
    proposer._mask = None
    proposer._session = session
    original_propose = Draft.propose
    monkeypatch.setattr(Draft, "propose", lambda _self, requests: ((0,), (0,)))
    prepared_sequences: list[tuple[int, ...]] = []
    append_accepted = DraftRequest.with_accepted

    def record_accepted(self: DraftRequest[str], accepted: Sequence[int]) -> DraftRequest[str]:
        request = append_accepted(self, accepted)
        prepared_sequences.append(tuple(request.tokens))
        return request

    monkeypatch.setattr(DraftRequest, "with_accepted", record_accepted)

    class TargetModel:
        rows = 1

        def __init__(self) -> None:
            self.calls: list[list[Request]] = []

        def forward(self, requests: Sequence[Request]) -> Tensor:
            self.calls.append(list(requests))
            return Tensor([request.tokens.values[-1] for request in requests])

    target_model = TargetModel()
    target = SimpleNamespace(
        pool=SimpleNamespace(block=16), device=target_device, rows=target_model.rows
    )
    speculative = Speculative(target.pool.block, target.rows, proposer, width=2)
    pool = SimpleNamespace(
        req_to_token=torch.tensor([[3 * 16] * 16, [5 * 16] * 16], dtype=torch.int64)
    )
    runner = SimpleNamespace(speculative=speculative, req_to_token_pool=pool, selected=set())
    target_worker = SimpleNamespace(
        runner=runner,
        model_config=SimpleNamespace(context_len=32),
        model_runner=SimpleNamespace(),
    )
    worker = object.__new__(Worker)
    worker.speculative = speculative
    worker.pool = pool
    worker.server_args = SimpleNamespace()
    worker._target_worker = target_worker
    worker.model_runner = target_worker.model_runner
    requests = [
        SimpleNamespace(
            rid="A",
            origin_input_ids=[1, 2],
            output_ids=[],
            kv=SimpleNamespace(req_pool_idx=0),
        ),
        SimpleNamespace(
            rid="B",
            origin_input_ids=[3, 4],
            output_ids=[],
            kv=SimpleNamespace(req_pool_idx=1),
        ),
    ]
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        reqs=requests,
        seq_lens=torch.tensor([1, 1]),
    )

    def target_row(token: int) -> Tensor:
        return target_model.forward(
            (Request(((0,),), 0, Tensor((token,)), engine.decoder.Keep.LAST),)
        )

    def forward(*_args: object, **_kwargs: object):
        yield [(0, 0)], target_row(5)
        yield [(0, 1)], target_row(6)
        assert entered.wait(5)
        assert not finished.is_set()
        next_output = target_row(9)
        target_progress.set()
        yield [(1, 0)], next_output
        yield [(1, 1)], target_row(10)

    monkeypatch.setattr(speculative_module.sequence, "forward", forward)
    result: list[object] = []
    errors: list[BaseException] = []

    def run_worker() -> None:
        try:
            result.append(worker.forward_batch_generation(batch))
        except BaseException as error:
            errors.append(error)

    thread = Thread(target=run_worker)
    thread.start()
    try:
        assert target_progress.wait(5)
        assert not finished.is_set()
        assert target_model.calls
        release.set()
        thread.join(5)
        assert not thread.is_alive()
        assert not errors
        assert finished.is_set()
        assert result
        assert result[0].accept_lens.tolist() == [1, 1]
        assert result[0].next_token_ids.tolist() == [5, 0, 9, 0]
        assert prepared_sequences == [(1, 2, 5), (3, 4, 9)]
        assert not session._pending

        monkeypatch.setattr(Draft, "propose", original_propose)
        proposals = proposer.propose(
            (
                Decoding("A", (1, 2, 5), 1, (3,)),
                Decoding("B", (3, 4, 9), 1, (5,)),
            )
        )
        assert proposals == ((0,), (0,))
        assert [request.tokens.values[-1] for call in draft_model.calls for request in call] == [
            5,
            9,
        ]
    finally:
        release.set()
        thread.join(5)
        session.close()
