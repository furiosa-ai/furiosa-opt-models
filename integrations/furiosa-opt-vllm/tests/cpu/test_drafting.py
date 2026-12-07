"""A draft model's proposals, checked on the host against a causal model held in memory.

- A draft model drafts each position after the first from the draft before it.
- A parallel draft model reads its mask token at every draft position after the first, in the
  calls that append the known tokens, as one forward of the known tokens and the masks would.
- No drafter call runs an adapter: the target alone runs a request's adapter.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from typing import Final, Protocol, cast

import numpy as np
import pytest
import torch
from huggingface_hub import hf_hub_download
from integrations.conftest import INVENTORY
from numpy.typing import NDArray
from test_vllm_platform import refused
from transformers import BambaConfig, MambaConfig, PretrainedConfig
from vllm import SamplingParams
from vllm.config import LoadConfig, ModelConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

import furiosa_opt_engine as engine
import furiosa_opt_engine.speculative as engine_speculative
from furiosa_opt_vllm import admission, checkpoint, drafting
from furiosa_opt_vllm import selection as selection_module
from furiosa_opt_vllm.additional import Section
from furiosa_opt_vllm.admission import Draft, Refused, speculative
from furiosa_opt_vllm.decoder import Decoder as ServedDecoder
from furiosa_opt_vllm.drafting import Drafter, Drafting
from furiosa_opt_vllm.generation import paged as generation_paged
from furiosa_opt_vllm.generation import sequence as generation_sequence
from furiosa_opt_vllm.runner import Runner
from furiosa_opt_vllm.selection import RejectionSampler, Speculation

TARGET: Final = "Qwen/Qwen3-0.6B"
PARALLEL: Final = "amd/PARD-Qwen3-0.6B"
VOCABULARY: Final = 151936
BLOCK: Final = 16
# One fake layer with a one-element key and value for each position, stored as BF16.
PAGE_BYTES: Final = BLOCK * 4
# Rows one call of the model in memory holds: fewer than a long prompt's or many masks' rows.
ROWS: Final = 8
PROMPTS: Final = {"short": list(range(100, 105)), "long": list(range(200, 200 + ROWS + 3))}
TABLES: Final = {"short": list(range(128)), "long": list(range(128, 256))}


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


def greedy(prefix: Sequence[int]) -> int:
    """The token the model in memory selects after `prefix`, which every token of it decides."""
    return zlib.crc32(np.asarray(prefix, dtype=np.int64).tobytes()) % VOCABULARY


@dataclass(frozen=True, slots=True)
class Tensor:
    """A tensor of the engine in memory, whose device is the host."""

    values: tuple[int, ...]

    @staticmethod
    def from_dlpack(value: NDArray[np.int32]) -> Tensor:
        return Tensor(tuple(int(item) for item in value))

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
    """A request of the engine in memory, with the arguments the drafter passes."""

    rows: Sequence[Sequence[int]]
    cached: int
    tokens: Tensor
    keep: engine.decoder.Keep | range
    adapter: int | None = field(default=None, kw_only=True)


@dataclass(slots=True)
class Cache:
    """Each written cache slot's token."""

    spec: object
    blocks: int
    slots: dict[int, int] = field(default_factory=dict)


@dataclass(slots=True)
class Model:
    """A causal model: a call writes each appended token at its slot and returns, for each kept
    row, `greedy` of the tokens its cache holds up to that row's position."""

    cache: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            pools=[SimpleNamespace(block=BLOCK, bytes=PAGE_BYTES)],
            groups=[
                SimpleNamespace(
                    pool=0,
                    kind=engine.decoder.Kind.Paged(),
                    layers=range(1),
                    window=None,
                )
            ],
        )
    )
    kv_cache: str = "bfloat16"
    rows: int = ROWS
    prompt_slots: int | None = None
    window: int = 2048
    output: engine.decoder.Output = field(default_factory=lambda: engine.decoder.Output.TOKENS)
    # Every call's requests, in call order.
    calls: list[list[Request]] = field(default_factory=list)

    def forward(
        self,
        requests: Sequence[Request],
        cache: Cache,
        _adapters: list[object | None] | None = None,
    ) -> Tensor:
        assert sum(len(request.tokens.values) for request in requests) <= self.rows
        self.calls.append(list(requests))
        kept: list[int] = []
        for request in requests:
            table = request.rows[0]

            def slot(position: int, table: Sequence[int] = table) -> int:
                return table[position // BLOCK] * BLOCK + position % BLOCK

            appended = len(request.tokens.values)
            for offset, token in enumerate(request.tokens.values):
                cache.slots[slot(request.cached + offset)] = token
            match request.keep:
                case range():
                    rows = request.keep
                case engine.decoder.Keep.ALL:
                    rows = range(appended)
                case engine.decoder.Keep.LAST:
                    rows = range(appended - 1, appended)
                case engine.decoder.Keep.NONE:
                    rows = range(0)
            kept.extend(
                (
                    greedy([cache.slots[slot(p)] for p in range(request.cached + row + 1)])
                    + (request.adapter + 1 if request.adapter is not None else 0)
                )
                % VOCABULARY
                for row in rows
            )
        return Tensor(tuple(kept))


def patch_forward(
    monkeypatch: pytest.MonkeyPatch,
    model: Model,
    forward: Callable[[Sequence[Request], Cache, list[object | None] | None], Tensor],
) -> None:
    """Replace one slotted fake model's forward method without changing its siblings."""
    original = Model.forward

    def dispatch(
        instance: Model,
        requests: Sequence[Request],
        cache: Cache,
        adapters: list[object | None] | None = None,
    ) -> Tensor:
        if instance is model:
            return forward(requests, cache, adapters)
        return original(instance, requests, cache, adapters)

    monkeypatch.setattr(Model, "forward", dispatch)


@dataclass(frozen=True, slots=True)
class Session:
    """A drafting of the two `PROMPTS` by the model in memory, and the runner whose batch and
    requests it reads."""

    drafting: Drafting
    model: Model
    cache: Cache
    runner: Runner

    def step(self, proposed: dict[str, list[int]], rejected: Sequence[str], count: int) -> None:
        """Sample a step's tokens, which reject a `rejected` request's first draft and accept every
        other's drafts and one more, then propose up to `count` drafts for each into `proposed`."""
        sampled = {
            req_id: [(proposed[req_id][0] + 1) % VOCABULARY]
            if req_id in rejected
            else [*proposed[req_id], 13]
            for req_id in PROMPTS
        }
        for req_id, tokens in sampled.items():
            self.runner.extend(self.runner.requests[req_id], tokens)
        drafts = self.drafting.propose(self.runner.input_batch, list(sampled.values()), count)
        proposed.update(zip(PROMPTS, drafts, strict=True))

    def known(self, req_id: str) -> list[int]:
        request = self.runner.requests[req_id]
        return [*PROMPTS[req_id], *request.output_token_ids]


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Callable[[VllmConfig], Session]:
    """A session of a configuration's draft model, run by the engine in memory."""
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
    monkeypatch.setattr(drafting, "engine", fake)
    monkeypatch.setattr(engine_speculative, "engine", fake)

    def start(config: VllmConfig) -> Session:
        draft = speculative(config, Section.parse(config))
        assert isinstance(draft, Draft)
        model = Model()
        runner = Runner(config)
        runner.input_batch = InputBatch(
            max_num_reqs=2,
            max_model_len=2048,
            max_num_batched_tokens=32,
            device=torch.device("cpu"),
            vocab_size=VOCABULARY,
            block_sizes=[BLOCK],
            kernel_block_sizes=[BLOCK],
            max_num_blocks_per_req=[128],
        )
        for req_id, prompt in PROMPTS.items():
            runner.requests[req_id] = CachedRequestState(
                req_id=req_id,
                prompt_token_ids=prompt,
                mm_features=[],
                sampling_params=SamplingParams(temperature=0),
                generator=None,
                block_ids=(TABLES[req_id],),
                num_computed_tokens=0,
                output_token_ids=[],
            )
            _ = runner.input_batch.add_request(runner.requests[req_id])
        # The engine in memory stands in for the engine's decoder, device and cache.
        decoder = cast("engine.Decoder", cast("object", model))
        placement = engine.Placement([0], range(8))
        device = cast("engine.Device", cast("object", SimpleNamespace(placement=placement)))
        drafter = Drafter(
            decoder,
            device,
            device,
            draft,
            checkpoint.Location("", {}),
            engine.LoadOptions(),
        )
        proposer = Drafting(drafter, 256, runner.requests)
        cache = cast("Cache", cast("object", proposer._session._cache))
        return Session(proposer, model, cache, runner)

    return start


def configuration(draft: str, *, parallel: bool) -> VllmConfig:
    draft_config = {"revision": INVENTORY.revisions[draft]} if draft in INVENTORY.revisions else {}
    return EngineArgs(
        model=TARGET,
        revision=INVENTORY.revisions[TARGET],
        dtype="bfloat16",
        max_model_len=2048,
        skip_tokenizer_init=True,
        speculative_config={
            "method": "draft_model",
            "model": draft,
            **draft_config,
            "num_speculative_tokens": 3,
            "parallel_drafting": parallel,
        },
    ).create_engine_config()


def test_reallocates_draft_cache_for_live_request_mapping(
    session: Callable[[VllmConfig], Session],
) -> None:
    """A resized target pool gets a fresh draft cache that reads the new request table."""
    run = session(configuration(TARGET, parallel=False))
    prior = run.drafting._session
    requests = run.runner.requests.copy()
    speculation = Speculation(cast(RejectionSampler, cast(object, None)), run.drafting)

    speculation.allocate(128, requests)

    assert isinstance(speculation.proposer, Drafting)
    assert speculation.proposer._session is not prior
    cache = speculation.proposer._session._cache
    assert cache is not None and cache.blocks == 128
    assert speculation.proposer._requests is requests


@pytest.mark.usefixtures("platform_env")
def test_drafts_one_ready_request_while_verifying_another(
    session: Callable[[VllmConfig], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The vLLM adapter overlaps B's proposals with independent verification for A."""
    run = session(configuration(TARGET, parallel=False))
    entered, release, finished, verified = Event(), Event(), Event(), Event()
    target_model, target_cache = Model(), Cache(run.model.cache, 8)
    target_output: list[tuple[int, ...]] = []
    forward = run.model.forward

    def blocked_forward(
        requests: Sequence[Request],
        cache: Cache,
        adapters: list[object | None] | None = None,
    ) -> Tensor:
        entered.set()
        assert release.wait(5)
        result = forward(requests, cache, adapters)
        finished.set()
        return result

    patch_forward(monkeypatch, run.model, blocked_forward)
    run.drafting._drafter = replace(
        run.drafting._drafter,
        device=cast(
            engine.Device,
            cast(object, SimpleNamespace(placement=object())),
        ),
    )
    selection = Speculation(cast(RejectionSampler, cast(object, None)), run.drafting)
    target_rows = {
        "short": [(Tensor((18,)), 0)],
        "long": [(Tensor((17,)), 0)],
    }
    reads: list[Mapping[str, Sequence[tuple[engine.HbmTensor, int]]]] = []
    read = selection_module.read

    def record_read(
        tokens: Mapping[str, Sequence[tuple[engine.HbmTensor, int]]],
    ) -> dict[str, list[int]]:
        reads.append(tokens)
        return read(tokens)

    monkeypatch.setattr(selection_module, "read", record_read)

    try:
        selection.prefetch(
            target_rows,
            run.runner.input_batch,
            2,
        )
        assert entered.wait(5)
        assert not finished.is_set()

        def verify_short() -> None:
            output = target_model.forward(
                (
                    Request(
                        ((0,),),
                        0,
                        Tensor(tuple(PROMPTS["short"])),
                        engine.decoder.Keep.LAST,
                    ),
                ),
                target_cache,
            )
            target_output.append(output.values)
            verified.set()

        target = Thread(target=verify_short)
        target.start()
        assert verified.wait(5)
        assert not finished.is_set()
        # vLLM updates its batch after target acceptance while draft input is already snapshotted.
        run.runner.extend(run.runner.requests["short"], [18])
        run.runner.extend(run.runner.requests["long"], [17])
        release.set()
        drafts = run.drafting.propose(run.runner.input_batch, [[18], [17]], 2)
        assert selection.take_accepted(target_rows, run.runner.input_batch) == {
            "short": [18],
            "long": [17],
        }
        assert len(reads) == 1
        target.join(5)
        assert not target.is_alive()
        assert target_output == [(greedy(PROMPTS["short"]),)]
        expected = [
            [
                greedy([*PROMPTS["short"], 18]),
                greedy([*PROMPTS["short"], 18, greedy([*PROMPTS["short"], 18])]),
            ],
            [
                greedy([*PROMPTS["long"], 17]),
                greedy([*PROMPTS["long"], 17, greedy([*PROMPTS["long"], 17])]),
            ],
        ]
        assert drafts == expected
        assert [request.tokens.values[0] for request in run.model.calls[0]] == [
            PROMPTS["short"][0],
            PROMPTS["long"][0],
        ]
    finally:
        release.set()
        run.drafting._session.close()


@pytest.mark.usefixtures("platform_env")
def test_serving_loop_prefetches_after_acceptance_during_later_target_calls(
    session: Callable[[VllmConfig], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overlap preserves per-request target adapters while drafts use the base model."""
    run = session(configuration(TARGET, parallel=False))
    entered, release, finished = Event(), Event(), Event()
    submitted, target_progress = Event(), Event()
    draft_forward = run.model.forward

    def blocked_draft(
        requests: Sequence[Request],
        cache: Cache,
        adapters: list[object | None] | None = None,
    ) -> Tensor:
        entered.set()
        assert release.wait(5)
        result = draft_forward(requests, cache, adapters)
        finished.set()
        return result

    patch_forward(monkeypatch, run.model, blocked_draft)
    target_model = Model(rows=1)
    target_device = cast(engine.Device, cast(object, SimpleNamespace(placement=object())))
    target_decoder = ServedDecoder(
        target_model,
        None,
        checkpoint.Location("", {}),
        engine.LoadOptions(),
        target_device,
        VOCABULARY,
    )
    run.runner.model = target_decoder
    run.runner.cache = Cache(target_model.cache, 256)
    run.runner.selection = Speculation(cast(RejectionSampler, cast(object, None)), run.drafting)
    adapter_slots = (object(), object())
    request_slots = {"short": 0, "long": 1}
    run.runner.adapters = SimpleNamespace(
        slots=list(adapter_slots),
        activate=lambda requests: {
            request.req_id: request_slots[request.req_id] for request in requests
        },
    )
    run.drafting._drafter = replace(
        run.drafting._drafter,
        device=cast(engine.Device, cast(object, SimpleNamespace(placement=object()))),
    )

    fake_engine = SimpleNamespace(
        Decoder=Model,
        HostTensor=Tensor,
        decoder=SimpleNamespace(
            Request=Request,
            Cache=Cache,
            Keep=engine.decoder.Keep,
            Output=engine.decoder.Output,
        ),
    )
    monkeypatch.setattr(generation_sequence, "engine", fake_engine)
    monkeypatch.setattr(generation_paged, "engine", fake_engine)

    target_forward = target_model.forward
    target_adapter_calls: set[int] = set()
    slots_by_blocks = {
        tuple(run.runner.requests[req_id].block_ids[0]): slot
        for req_id, slot in request_slots.items()
    }

    def verify_target(
        requests: Sequence[Request],
        cache: Cache,
        adapters: list[object | None] | None = None,
    ) -> Tensor:
        if submitted.is_set():
            assert entered.wait(5)
            target_progress.set()
        result = target_forward(requests, cache, adapters)
        output = 0
        for request in requests:
            slot = slots_by_blocks[tuple(request.rows[0])]
            assert request.adapter == slot
            target_adapter_calls.add(slot)
            match request.keep:
                case range() as rows:
                    kept_rows = rows
                case engine.decoder.Keep.ALL:
                    kept_rows = range(len(request.tokens.values))
                case engine.decoder.Keep.LAST:
                    kept_rows = range(len(request.tokens.values) - 1, len(request.tokens.values))
                case engine.decoder.Keep.NONE:
                    kept_rows = range(0)
            for row in kept_rows:
                prefix = [
                    cache.slots[request.rows[0][position // BLOCK] * BLOCK + position % BLOCK]
                    for position in range(request.cached + row + 1)
                ]
                expected = (greedy(prefix) + slot + 1) % VOCABULARY
                assert result.values[output] == expected
                output += 1
        assert adapters == list(adapter_slots)
        return result

    patch_forward(monkeypatch, target_model, verify_target)
    selection = cast(Speculation, run.runner.selection)
    prefetch = Speculation.prefetch

    def submitted_prefetch(
        self: Speculation,
        tokens: Mapping[str, Sequence[tuple[engine.HbmTensor, int]]],
        batch: InputBatch,
        count: int,
    ) -> None:
        prefetch(self, tokens, batch, count)
        submitted.set()

    monkeypatch.setattr(Speculation, "prefetch", submitted_prefetch)

    batch = run.runner.input_batch
    batch.spec_token_ids = [[23] for _ in batch.req_ids]
    scheduler = SimpleNamespace(
        num_scheduled_tokens={
            req_id: run.runner.requests[req_id].num_tokens + 1 for req_id in batch.req_ids
        },
        scheduled_spec_decode_tokens={req_id: [23] for req_id in batch.req_ids},
        num_spec_tokens_to_schedule=1,
    )

    try:
        _ = generation_sequence.forward(run.runner, target_decoder, scheduler)
        assert submitted.is_set()
        assert target_progress.is_set()
        assert not finished.is_set()
        assert run.runner.pending is not None
        values = run.runner.pending[1].values
        accepted_tokens = selection.take_accepted(values, batch)
        assert set(accepted_tokens) == set(batch.req_ids)
        assert target_adapter_calls == {0, 1}
        for req_id in batch.req_ids:
            run.runner.extend(run.runner.requests[req_id], accepted_tokens[req_id])
        release.set()
        selection.propose(
            batch,
            [accepted_tokens.get(req_id, []) for req_id in batch.req_ids],
            1,
        )
        assert not run.drafting._session._pending
        assert selection.drafts is not None
        assert selection.drafts.req_ids == batch.req_ids
        assert all(request.adapter is None for call in run.model.calls for request in call)
        assert run.model.calls[0][0].tokens.values == tuple(
            [*PROMPTS["short"], *accepted_tokens["short"]]
        )
    finally:
        release.set()
        run.drafting._session.close()


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("changed_row", [False, True], ids=["new-output", "new-row"])
def test_take_accepted_rereads_rows_when_prefetch_rows_changed(
    session: Callable[[VllmConfig], Session],
    changed_row: bool,
) -> None:
    run = session(configuration(TARGET, parallel=False))
    run.drafting._drafter = replace(
        run.drafting._drafter,
        device=cast(engine.Device, cast(object, SimpleNamespace(placement=object()))),
    )
    selection = Speculation(cast(RejectionSampler, cast(object, None)), run.drafting)
    batch = run.runner.input_batch
    batch.spec_token_ids = [[14], [14]]
    old_output = Tensor((13, 17))
    old_rows = {"short": [(old_output, 0), (old_output, 1)]}

    try:
        selection.prefetch(old_rows, batch, 1)

        current = old_output if changed_row else Tensor((15, 16))
        rows = [(current, 1), (current, 0)] if changed_row else [(current, 0), (current, 1)]
        expected = {"short": [17]} if changed_row else {"short": [15]}
        assert selection.take_accepted({"short": rows}, batch) == expected
        assert not selection._accepted
    finally:
        run.drafting._session.close()


@pytest.mark.usefixtures("platform_env")
def test_take_accepted_does_not_read_reused_rows_again(
    session: Callable[[VllmConfig], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = session(configuration(TARGET, parallel=False))
    run.drafting._drafter = replace(
        run.drafting._drafter,
        device=cast(engine.Device, cast(object, SimpleNamespace(placement=object()))),
    )
    selection = Speculation(cast(RejectionSampler, cast(object, None)), run.drafting)
    batch = run.runner.input_batch
    batch.spec_token_ids = [[14], [14]]
    output = Tensor((13, 17))
    rows = {"short": [(output, 0), (output, 1)]}

    try:
        selection.prefetch(rows, batch, 1)
        monkeypatch.setattr(selection_module, "read", lambda _tokens: pytest.fail("duplicate read"))

        assert selection.take_accepted(rows, batch) == {"short": [13]}
    finally:
        run.drafting._session.close()


@pytest.mark.usefixtures("platform_env")
def test_take_accepted_directly_reads_all_rows_without_early_acceptance(
    session: Callable[[VllmConfig], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = session(configuration(TARGET, parallel=False))
    selection = Speculation(cast(RejectionSampler, cast(object, None)), run.drafting)
    batch = run.runner.input_batch
    batch.spec_token_ids = [[], []]
    rows = {"short": [(Tensor((13,)), 0)]}
    reads: list[Mapping[str, Sequence[tuple[engine.HbmTensor, int]]]] = []
    read = selection_module.read

    def record_read(
        current: Mapping[str, Sequence[tuple[engine.HbmTensor, int]]],
    ) -> dict[str, list[int]]:
        reads.append(current)
        return read(current)

    monkeypatch.setattr(selection_module, "read", record_read)

    try:
        assert selection.take_accepted(rows, batch) == {"short": [13]}
        assert reads == [rows]
        assert reads[0] is rows
    finally:
        run.drafting._session.close()


@pytest.mark.usefixtures("platform_env")
def test_take_accepted_empty_rows_discards_early_acceptance(
    session: Callable[[VllmConfig], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = session(configuration(TARGET, parallel=False))
    selection = Speculation(cast(RejectionSampler, cast(object, None)), run.drafting)
    selection._accepted["short"] = selection_module._Accepted((), (13,))
    monkeypatch.setattr(
        selection_module, "read", lambda _tokens: pytest.fail("empty rows must not be read")
    )

    try:
        assert selection.take_accepted({}, run.runner.input_batch) == {}
        assert not selection._accepted
    finally:
        run.drafting._session.close()


@pytest.mark.usefixtures("platform_env")
def test_colocated_drafting_waits_for_target_completion(
    session: Callable[[VllmConfig], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = session(configuration(TARGET, parallel=False))
    target_completed = Event()
    forward = run.model.forward

    def draft_after_target(
        requests: Sequence[Request], cache: Cache, adapters: list[object | None] | None = None
    ) -> Tensor:
        assert target_completed.is_set()
        return forward(requests, cache, adapters)

    patch_forward(monkeypatch, run.model, draft_after_target)
    run.drafting._drafter = replace(
        run.drafting._drafter,
        device=run.drafting._drafter.target_device,
    )
    selection = Speculation(cast(RejectionSampler, cast(object, None)), run.drafting)
    batch = run.runner.input_batch

    try:
        selection.prefetch({"short": [(Tensor((18,)), 0)]}, batch, 1)
        assert not run.drafting._session._pending
        assert not run.model.calls

        target_completed.set()
        run.runner.extend(run.runner.requests["short"], [18])
        drafts = run.drafting.propose(batch, [[18], []], 1)

        assert drafts[0]
        assert run.model.calls
    finally:
        run.drafting._session.close()


@pytest.mark.usefixtures("platform_env")
def test_retiring_one_prefetched_request_keeps_its_batched_sibling(
    session: Callable[[VllmConfig], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """vLLM retirement drains a shared job and leaves the live sibling's proposal ordered."""
    run = session(configuration(TARGET, parallel=False))
    entered, release, retired = Event(), Event(), Event()
    forward = run.model.forward

    def blocked_forward(
        requests: Sequence[Request],
        cache: Cache,
        adapters: list[object | None] | None = None,
    ) -> Tensor:
        entered.set()
        assert release.wait(5)
        return forward(requests, cache, adapters)

    patch_forward(monkeypatch, run.model, blocked_forward)
    try:
        run.drafting.prefetch(run.runner.input_batch, {"short": [11], "long": [12]}, 1)
        job = next(iter(run.drafting._session._pending))
        assert entered.wait(5)
        waiting = observe_job_wait(job, monkeypatch)

        def retire_short() -> None:
            run.drafting.retire("short")
            retired.set()

        thread = Thread(target=retire_short)
        thread.start()
        assert waiting.wait(5)
        assert not retired.is_set()
        release.set()
        thread.join(5)
        assert not thread.is_alive()
        assert retired.is_set()
        assert "short" not in run.drafting._session._held
        assert "long" in run.drafting._session._held

        run.runner.extend(run.runner.requests["short"], [11])
        run.runner.extend(run.runner.requests["long"], [12])
        proposals = run.drafting.propose(run.runner.input_batch, [[11], [12]], 1)
        assert proposals == [
            [greedy([*PROMPTS["short"], 11])],
            [greedy([*PROMPTS["long"], 12])],
        ]
    finally:
        release.set()
        run.drafting._session.close()


# A step's tokens accept every draft, or reject the first draft of one request.
STEPS: Final = [(), ("short",), ("long",)]
# Three drafts fit one call; ten put their nine masks over two of the model's calls.
COUNTS: Final = [3, 10]


@pytest.mark.usefixtures("platform_env")
def test_uses_each_cache_group_and_tightest_capacity(
    session: Callable[[VllmConfig], Session],
) -> None:
    """Host planner wiring keeps each group table and clips to the shortest group capacity."""
    run = session(configuration(TARGET, parallel=False))
    tables = ((128, 129), (512,))
    cache = SimpleNamespace(
        pools=[
            SimpleNamespace(block=BLOCK, bytes=PAGE_BYTES),
            SimpleNamespace(block=8, bytes=8 * 4),
        ],
        groups=[
            SimpleNamespace(
                pool=0,
                kind=engine.decoder.Kind.Paged(),
                layers=range(1),
                window=None,
            ),
            SimpleNamespace(
                pool=1,
                kind=engine.decoder.Kind.Paged(),
                layers=range(1, 2),
                window=BLOCK,
            ),
        ],
    )
    run.model.cache = cache
    run.runner.requests["short"] = replace(run.runner.requests["short"], block_ids=tables)

    prior = run.drafting._drafter
    drafter = Drafter(
        cast("engine.Decoder", cast("object", run.model)),
        prior.device,
        prior.target_device,
        prior.draft,
        prior.location,
        prior.options,
    )
    multi_group = Drafting(drafter, 256, run.runner.requests)
    proposals = multi_group.propose(run.runner.input_batch, [[13], []], 6)

    assert len(proposals[0]) == 4
    assert proposals[1] == []
    assert run.model.calls
    assert all(
        tuple(tuple(row) for row in request.rows) == tables
        for call in run.model.calls
        for request in call
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("count", COUNTS)
def test_drafts_from_previous_draft(session: Callable[[VllmConfig], Session], count: int) -> None:
    """Each request's drafts continue its known tokens greedily, one draft after another, also
    after rejected and accepted drafts and for known tokens that take more than one call."""
    run = session(configuration(TARGET, parallel=False))
    proposed: dict[str, list[int]] = {req_id: [] for req_id in PROMPTS}
    for rejected in STEPS:
        run.step(proposed, rejected, count)
        for req_id in PROMPTS:
            expected = run.known(req_id)
            for _ in range(count):
                expected.append(greedy(expected))
            assert proposed[req_id] == expected[-count:], (rejected, req_id)


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("count", COUNTS)
def test_drafts_in_parallel(session: Callable[[VllmConfig], Session], count: int) -> None:
    """A parallel draft model's drafts are its greedy tokens at the last known position and at
    `count - 1` mask tokens after it, which its calls write there: proposed together, after
    rejected and accepted drafts, and for known tokens and masks that take more than one call."""
    mask = json.loads(
        Path(
            hf_hub_download(PARALLEL, "config.json", revision=INVENTORY.revisions[PARALLEL])
        ).read_text()
    )["pard_token"]
    run = session(configuration(PARALLEL, parallel=True))
    proposed: dict[str, list[int]] = {req_id: [] for req_id in PROMPTS}
    for rejected in STEPS:
        run.step(proposed, rejected, count)
        for req_id in PROMPTS:
            known = run.known(req_id)
            expected = [greedy(known + [mask] * offset) for offset in range(count)]
            assert proposed[req_id] == expected, (rejected, req_id)
            table = TABLES[req_id]
            written = [
                run.cache.slots[table[p // BLOCK] * BLOCK + p % BLOCK]
                for p in range(len(known), len(known) + count - 1)
            ]
            assert written == [mask] * (count - 1), (rejected, req_id)


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(("draft", "parallel"), [(TARGET, False), (PARALLEL, True)])
def test_drafts_without_adapters(
    session: Callable[[VllmConfig], Session], draft: str, *, parallel: bool
) -> None:
    """A drafter's calls run the base model: no request names an adapter slot."""
    run = session(configuration(draft, parallel=parallel))
    proposed: dict[str, list[int]] = {req_id: [] for req_id in PROMPTS}
    for rejected in STEPS:
        run.step(proposed, rejected, 3)
    assert run.model.calls
    assert all(request.adapter is None for call in run.model.calls for request in call)


def parallel_draft(directory: Path, settings: dict[str, object]) -> EngineArgs:
    """The target drafted in parallel by the parallel draft model's config with `settings` over
    its mask token, saved in `directory`."""
    config = json.loads(
        Path(
            hf_hub_download(PARALLEL, "config.json", revision=INVENTORY.revisions[PARALLEL])
        ).read_text()
    )
    del config["pard_token"]
    (directory / "config.json").write_text(json.dumps(config | settings))
    return EngineArgs(
        model=TARGET,
        revision=INVENTORY.revisions[TARGET],
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={
            "method": "draft_model",
            "model": str(directory),
            "num_speculative_tokens": 3,
            "parallel_drafting": True,
        },
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "settings",
    [
        {"pard_token": VOCABULARY},
        {"pard_token": -1},
        {"ptd_token_id": VOCABULARY + 7},
        {"pard_token": True},
        {},
    ],
    ids=["past-vocabulary", "negative", "ptd-past-vocabulary", "bool", "none"],
)
def test_refuses_mask_outside_vocabulary(tmp_path: Path, settings: dict[str, object]) -> None:
    """The engine reads no token ID, so startup refuses parallel drafting unless the draft config
    names a mask token in the draft vocabulary, before any weight loads."""
    error: Refused = refused(parallel_draft(tmp_path, settings))
    assert error.option == "speculative_config.parallel_drafting"
    assert "draft vocabulary" in error.requirement
    assert repr(next(iter(settings.values()), None)) in error.requirement


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "recurrent",
    [
        BambaConfig(architectures=["BambaForCausalLM"], vocab_size=VOCABULARY),
        MambaConfig(architectures=["MambaForCausalLM"], vocab_size=VOCABULARY),
    ],
    ids=["hybrid", "recurrent"],
)
def test_refuses_recurrent_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recurrent: PretrainedConfig
) -> None:
    """This proposer rewrites attention blocks but has no recurrent-state snapshot path."""
    recurrent.save_pretrained(tmp_path)
    read: list[str] = []

    # An engine that serves every architecture reads each checkpoint it is asked about.
    def serves(
        _model: ModelConfig, _load: LoadConfig, option: str, _options: engine.LoadOptions
    ) -> None:
        read.append(option)

    monkeypatch.setattr(admission, "verify_checkpoint", serves)
    error = refused(
        EngineArgs(
            model=TARGET,
            revision=INVENTORY.revisions[TARGET],
            dtype="bfloat16",
            skip_tokenizer_init=True,
            speculative_config={
                "method": "draft_model",
                "model": str(tmp_path),
                "num_speculative_tokens": 3,
            },
        )
    )
    assert (error.option, error.requirement) == (
        "speculative_config.model",
        "speculative decoding requires an attention-cache rollback path; recurrent-state rollback "
        + "is unsupported",
    )
    assert "speculative_config.model" not in read


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "settings",
    [
        {"pard_token": 151670},
        {"ptd_token_id": 151671},
        {"mask_token_id": 151672},
        {"mask_token_id": None, "pard_token": 151670},
        {"mask_token_id": 151672, "pard_token": 151670},
        {"pard_token": 151670, "ptd_token_id": 151671},
        {"dflash_config": {"mask_token_id": 151673}, "mask_token_id": 151672},
        {"dflash_config": {"block_size": 16}, "pard_token": 151670},
        {"dspark_noise_token_id": 151674, "pard_token": 151670},
        {"mask_token_id": 151672, "dspark_noise_token_id": 151674},
    ],
    ids=[
        "pard",
        "ptd",
        "mask",
        "mask-none",
        "mask-first",
        "pard-first",
        "dflash-first",
        "dflash-without-mask",
        "dspark-first",
        "mask-before-dspark",
    ],
)
def test_reads_upstream_mask_token(tmp_path: Path, settings: dict[str, object]) -> None:
    """Parallel drafting reads the mask token vLLM's own proposer reads of the draft config."""
    config = parallel_draft(tmp_path, settings).create_engine_config()
    draft = speculative(config, Section.parse(config))
    assert isinstance(draft, Draft)
    assert config.speculative_config is not None
    upstream = SpecDecodeBaseProposer.__new__(SpecDecodeBaseProposer)
    upstream.draft_model_config = config.speculative_config.draft_model_config
    upstream.pass_hidden_states_to_model = False
    _ = getattr(upstream, "_init_parallel_drafting_params")()  # noqa: B009
    assert draft.mask == upstream.parallel_drafting_token_id
