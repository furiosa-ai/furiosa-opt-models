"""Select each scheduled request's next token with SGLang's generation contract.

- A step returns once its engine calls are submitted, without waiting for them.
- A greedy step whose causal model selects tokens on the device (`Sampled`) leaves them there: the
  plugin's hook reads them as SGLang processes the step (`Sampled.collect`), and each request's next
  decode row takes its token on the device, so the next step need not wait for this one.
- A request needing sampling or vocabulary controls reads shared logits for SGLang's sampler.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, assert_never, cast, final

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

import furiosa_opt_engine as engine
from furiosa_opt_sglang.batch import Batch
from furiosa_opt_sglang.decoder import RELEASED, Decoder
from furiosa_opt_sglang.generation import sequence
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.watermarking.core import WatermarkState

    from furiosa_opt_sglang.runner import Runner

    # One engine call's output rows, with the (request, row) pair each holds.
    Output = tuple[list[tuple[int, int]], engine.HbmTensor]


class _WatermarkStateApi(Protocol):
    """The private SGLang state operations used to preserve its TextSeal contract."""

    def _watermark_batch_config(
        self, sampling: SamplingBatchInfo
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def _new_context_mask(
        self,
        req_pool_indices: torch.Tensor,
        context_hashes: torch.Tensor,
        eligible: torch.Tensor,
    ) -> torch.Tensor: ...

    def _dual_key_rows(
        self, req_pool_indices: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]: ...

    def _record_contexts(
        self,
        req_pool_indices: torch.Tensor,
        context_hashes: torch.Tensor,
        selected: torch.Tensor,
    ) -> None: ...


# PyTorch erases element types from tensor list conversion.
integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)
UINT32_RANGE = 1 << 32
_KEY_COLUMN = 0
_TOP_K_COLUMN = 1
_ELIGIBLE_COLUMN = 2
_TEMPERATURE_COLUMN = 0
_TOP_P_COLUMN = 1
_MIN_P_COLUMN = 2


@dataclass(frozen=True, slots=True)
class Schedule:
    """Copy scheduler framing and score selection before device execution."""

    inputs: Batch
    extend: bool
    logprob: bool
    starts: tuple[int, ...]
    top: tuple[int, ...]
    ids: tuple[tuple[int, ...], ...]
    targets: tuple[tuple[int, ...], ...]

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(len(tokens) for tokens in self.inputs.tokens)

    @classmethod
    def parse(cls, batch: ScheduleBatch) -> Schedule:
        extend = batch.forward_mode.is_extend()
        if not (extend or batch.forward_mode.is_decode()):
            raise ValueError(f"unsupported forward mode {batch.forward_mode}")
        lengths = batch.extend_lens if extend else [1] * len(batch.reqs)
        inputs = Batch.parse(integers(batch.input_ids), lengths, integers(batch.seq_lens))
        sources = batch.encoder_lens_cpu or [0] * len(lengths)
        return cls(
            inputs,
            extend,
            bool(batch.return_logprob),
            tuple(batch.extend_logprob_start_lens) if extend else (),
            tuple(batch.top_logprobs_nums or [0] * len(lengths)),
            tuple(tuple(ids or ()) for ids in (batch.token_ids_logprobs or [()] * len(lengths))),
            tuple(
                tuple(
                    request.full_untruncated_fill_ids[position]
                    if position < len(request.full_untruncated_fill_ids)
                    else 0
                    for position in range(cached + source + 1, cached + source + length + 1)
                )
                for request, cached, source, length in zip(
                    batch.reqs, inputs.cached, sources, lengths, strict=True
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class Token:
    """A request slot's next token: a row of the tokens a greedy step selected on the device."""

    tokens: engine.HbmTensor
    row: int

    def operand(self) -> engine.HbmTensor:
        return self.tokens[self.row : self.row + 1]


@final
class Sampled(GenerationBatchResult):
    """A greedy step whose tokens stay on the device until SGLang processes the step."""

    def __init__(self, calls: tuple[Output, ...], size: int) -> None:
        # SGLang copies and relays these zeros before it processes the step; the decode rows that
        # follow take the device's tokens instead.
        super().__init__(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.zeros(size, dtype=torch.int64),
            can_run_cuda_graph=False,
        )
        self.size = size
        self.calls = calls

    def collect(self) -> None:
        """Replace the step's tokens in the result SGLang is about to process, once."""
        if not self.calls:
            return
        ids = torch.zeros(self.size, dtype=torch.int64)
        for kept, tokens in self.calls:
            rows = torch.tensor([i for i, _ in kept])
            ids[rows] = torch.tensor(tokens.to_host().numpy()[: len(kept)], dtype=torch.int64)
        self.next_token_ids = ids
        self.calls = ()


@dataclass(slots=True)
class _TextSealState:
    """Keep SGLang's request and context bookkeeping while selecting through opt-engine."""

    native: WatermarkState

    def __getattr__(self, name: str) -> object:
        return getattr(self.native, name)

    def init_from_prompt(
        self,
        req_pool_indices: torch.Tensor,
        prompt_tail_ids: Sequence[Sequence[int] | None] | None,
        context_hash_history: Sequence[Sequence[int] | None] | None = None,
    ) -> None:
        self.native.init_from_prompt(req_pool_indices, prompt_tail_ids, context_hash_history)

    def append(self, req_pool_indices: torch.Tensor, token_ids: torch.Tensor) -> None:
        self.native.append(req_pool_indices, token_ids)

    def force(
        self,
        logits: torch.Tensor,
        req_pool_indices: torch.Tensor,
        sampling: SamplingBatchInfo,
    ) -> None:
        state = self.native
        private_state = cast(_WatermarkStateApi, cast(object, state))
        keys, windows, enabled = private_state._watermark_batch_config(sampling)  # pyright: ignore[reportPrivateUsage]
        contexts_tensor, lengths = state.contexts_tail(req_pool_indices, windows)
        context_values = contexts_tensor.detach().cpu().tolist()
        length_values = lengths.detach().cpu().tolist()
        contexts = [
            tokens[:length] for tokens, length in zip(context_values, length_values, strict=True)
        ]
        host_logits = logits.detach().cpu().float()
        finite = torch.isfinite(host_logits)
        selectable = finite.any(dim=1) & ~torch.isnan(host_logits).any(dim=1)
        selectable &= ~torch.isposinf(host_logits).any(dim=1)
        hashes = engine.generation.textseal_context_hashes(contexts)
        device = state.token_ids.device
        context_hashes = torch.tensor(hashes, dtype=torch.int64, device=device)
        eligible = private_state._new_context_mask(  # pyright: ignore[reportPrivateUsage]
            req_pool_indices,
            context_hashes,
            enabled & (sampling.top_ks > 1) & (lengths > 0) & selectable.to(device),
        )
        key_b, mixing_thresholds = private_state._dual_key_rows(req_pool_indices)  # pyright: ignore[reportPrivateUsage]
        integer_fields = [keys, sampling.top_ks, eligible]
        key_b_index = None
        if key_b is not None:
            key_b_index = len(integer_fields)
            integer_fields.append(key_b)
        mixing_index = None
        if mixing_thresholds is not None:
            mixing_index = len(integer_fields)
            integer_fields.append(mixing_thresholds)
        integer_rows = (
            torch.stack([field.to(dtype=torch.int64) for field in integer_fields], dim=1)
            .detach()
            .cpu()
            .tolist()
        )
        float_rows = (
            torch.stack(
                (
                    sampling.temperatures.detach().reshape(-1),
                    sampling.top_ps,
                    sampling.min_ps,
                ),
                dim=1,
            )
            .detach()
            .cpu()
            .tolist()
        )
        key_values = [row[_KEY_COLUMN] for row in integer_rows]
        key_b_values = (
            [row[key_b_index] for row in integer_rows] if key_b_index is not None else None
        )
        mix = (
            [row[mixing_index] / UINT32_RANGE for row in integer_rows]
            if mixing_index is not None
            else None
        )
        strategy = engine.generation.TextSealWatermark(
            key_values,
            key_b_values,
            mix,
            state.max_probability,
        )
        options = engine.generation.WatermarkSampling(
            [row[_TEMPERATURE_COLUMN] for row in float_rows],
            [row[_TOP_K_COLUMN] for row in integer_rows],
            [row[_TOP_P_COLUMN] for row in float_rows],
            [row[_MIN_P_COLUMN] for row in float_rows],
            [bool(row[_ELIGIBLE_COLUMN]) for row in integer_rows],
        )
        selected = strategy.apply(
            host_logits.numpy(),
            contexts,
            options,
            context_hashes=hashes,
        )
        if host_logits.data_ptr() != logits.data_ptr():
            # CPU FP32 inputs can alias through `.cpu().float()`; copy back only when staging or
            # conversion allocated separate storage.
            logits.copy_(host_logits.to(device=logits.device, dtype=logits.dtype))
        private_state._record_contexts(  # pyright: ignore[reportPrivateUsage]
            req_pool_indices,
            context_hashes,
            torch.tensor(selected, dtype=torch.bool, device=device),
        )


def issue(
    runner: Runner, model: Model, batch: ScheduleBatch, *, overlap: bool
) -> GenerationBatchResult:
    """Submit the step's engine calls and return its result without waiting for them; with
    `overlap`, SGLang processes the step before this one while the device runs."""
    issued = runner.issued
    # SGLang processes a step before it issues the second one after it, or the next one without
    # overlap, and the plugin's hook collects a greedy step's tokens as SGLang processes it.
    while len(issued) > (1 if overlap else 0):
        match issued.popleft():
            case Sampled(calls=calls) if calls:
                raise RuntimeError("SGLang processed a greedy step without collecting its tokens")
            case Sampled():
                pass
    schedule = Schedule.parse(batch)
    sampling = batch.sampling_info
    # SGLang fills the step's grammars as it builds a ForwardBatch, which the engine call skips.
    sampling.grammars = [request.grammar for request in batch.reqs] if batch.has_grammar else None  # pyright: ignore[reportAttributeAccessIssue]
    # SGLang's overlap loop hands the step a copy that holds its penalties; its other loop hands its
    # own, which keeps changing.
    if sampling.penalizer_orchestrator is not None:
        sampling = sampling.copy_for_forward()
    greedy = device_argmax(model, sampling, logprob=schedule.logprob)
    causal = _causal_decoder(model)
    if greedy is None and causal is None:
        raise NotImplementedError("the loaded model has no served vocabulary logits")
    selected = runner.selected
    slots = integers(batch.req_pool_indices)
    # A decoding request's one row is the token its last step selected.
    decode, running = batch.forward_mode.is_decode(), set(batch.decoding_reqs or ())
    feed = {
        i: token.operand()
        for i, request in enumerate(batch.reqs)
        if (decode or request in running) and (token := selected.get(slots[i])) is not None
    }
    outputs = tuple(
        sequence.forward(
            runner,
            batch,
            schedule.inputs,
            every=schedule.logprob,
            feed=feed,
            logits=greedy is None,
        )
    )
    if greedy is None:
        vocab = sampling.vocab_size
        logits = _assemble_logits(outputs, len(slots), vocab)
        input_logprobs = (
            _input_token_logprobs(outputs, schedule, vocab)
            if schedule.logprob and schedule.extend
            else None
        )
        return _sample_logits(
            runner,
            batch,
            sampling,
            logits,
            slots,
            input_logprobs,
            deferred=overlap,
        )
    calls = tuple((kept, tokens) for kept, tokens in outputs if kept)
    for kept, tokens in calls:
        selected.update((slots[i], Token(tokens, row)) for row, (i, _) in enumerate(kept))
    result = Sampled(calls, len(slots))
    issued.append(result)
    return result


def device_argmax(
    model: Model, sampling: SamplingBatchInfo, *, logprob: bool
) -> engine.Decoder | None:
    """The causal model whose device argmax selects the tokens SGLang's sampler would for an
    unmodified greedy step."""
    causal = _causal_decoder(model)
    if causal is None:
        return None
    greedy = (
        sampling.is_all_greedy
        and not logprob
        and not sampling.grammars
        and sampling.logit_bias is None
        and sampling.acc_additive_penalties is None
        and sampling.acc_scaling_penalties is None
        and sampling.sampling_mask_batch_indices is None
        and not sampling.has_custom_logit_processor
        and not sampling.has_watermark_candidates
    )
    return causal if greedy else None


def _causal_decoder(model: Model) -> engine.Decoder | None:
    """The model's causal decoder when it returns greedy tokens or vocabulary scores."""
    match model:
        case Model(
            core=Decoder(model=engine.Decoder(output=engine.decoder.Output.TOKENS) as causal)
        ):
            return causal
        case Model(core=Decoder(model=None)):
            raise RuntimeError(RELEASED)
        case Model():
            return None
        case _:
            assert_never(model)


def _assemble_logits(
    outputs: Sequence[tuple[list[tuple[int, int]], engine.HbmTensor]],
    rows: int,
    vocabulary: int,
) -> torch.Tensor:
    """Select each request's last input row and zero only missing requests."""
    groups: list[tuple[list[tuple[int, int]], torch.Tensor]] = []
    dense_rows: list[torch.Tensor] = []
    next_row = 0
    dense = True
    for kept, scores in outputs:
        # The native sampler applies biases, grammars and other transforms to FP32 logits. The
        # model's shared vocabulary projection is BF16, so preserve that contract on the dense
        # fast path just as the indexed assembly path below does.
        host = torch.as_tensor(scores.to_host().numpy()).float()
        if kept:
            request_rows = torch.tensor([request for request, _ in kept], dtype=torch.int64)
            dense &= request_rows.numel() == host.shape[0] and torch.equal(
                request_rows,
                torch.arange(next_row, next_row + request_rows.numel()),
            )
            if dense:
                dense_rows.append(host[:, :vocabulary])
            next_row += request_rows.numel()
        groups.append((kept, host))
    if dense and next_row == rows:
        if not dense_rows:
            return torch.empty((rows, vocabulary), dtype=torch.float32)
        return dense_rows[0] if len(dense_rows) == 1 else torch.cat(dense_rows)

    # Logprob prefill keeps every input row. Duplicate indices in index_copy_ race under
    # parallel CPU copies, so choose one final row before writing each request's scores.
    final_rows: dict[int, tuple[int, torch.Tensor]] = {}
    for kept, host in groups:
        for index, (request, position) in enumerate(kept):
            previous = final_rows.get(request)
            if previous is None or position >= previous[0]:
                final_rows[request] = (position, host[index, :vocabulary])

    logits = torch.zeros((rows, vocabulary), dtype=torch.float32)
    for request, (_, scores) in final_rows.items():
        logits[request].copy_(scores)
    return logits


def _sample_logits(
    runner: Runner,
    batch: ScheduleBatch,
    sampling: SamplingBatchInfo,
    logits: torch.Tensor,
    slots: Sequence[int],
    input_token_logprobs: torch.Tensor | None = None,
    *,
    deferred: bool = False,
) -> GenerationBatchResult:
    """Adapt shared scores to SGLang's controls, sampler state, and result carrier."""
    forward = ForwardBatch.init_new(
        batch,
        runner,
        return_hidden_states_before_norm=False,
    )
    forward.sampling_info = sampling
    output = LogitsProcessorOutput(next_token_logits=logits)
    output.input_token_logprobs = input_token_logprobs
    watermark_state = runner.watermark_state
    if deferred:
        result = GenerationBatchResult(
            logits_output=output,
            next_token_ids=torch.zeros(len(slots), dtype=torch.int64),
            can_run_cuda_graph=False,
        )

        def sample() -> GenerationBatchResult:
            if watermark_state is not None and sampling.has_watermark_candidates:
                runner.watermark_state = cast(
                    "WatermarkState", cast(object, _TextSealState(watermark_state))
                )
            try:
                result.next_token_ids = runner.sample(output, forward)
            finally:
                runner.watermark_state = watermark_state
            for slot in slots:
                runner.selected.pop(slot, None)
            return result

        result.delay_sample_func = sample
        return result

    if watermark_state is not None and sampling.has_watermark_candidates:
        runner.watermark_state = cast(
            "WatermarkState", cast(object, _TextSealState(watermark_state))
        )
    try:
        tokens = runner.sample(output, forward)
    finally:
        runner.watermark_state = watermark_state
    for slot in slots:
        runner.selected.pop(slot, None)
    return GenerationBatchResult(
        logits_output=output,
        next_token_ids=tokens,
        can_run_cuda_graph=False,
    )


def _input_token_logprobs(
    outputs: Sequence[tuple[list[tuple[int, int]], engine.HbmTensor]],
    schedule: Schedule,
    vocabulary: int,
) -> torch.Tensor:
    """Score the requested prefill tokens from the logits for their preceding input rows."""
    values: list[torch.Tensor] = []
    for kept, scores in outputs:
        host = torch.as_tensor(scores.to_host().numpy()).float()
        for row, (request, position) in enumerate(kept):
            if position < schedule.starts[request]:
                continue
            target = schedule.targets[request][position]
            values.append(torch.log_softmax(host[row, :vocabulary], dim=-1)[target])
    return torch.stack(values) if values else torch.empty(0, dtype=torch.float32)
