"""Select each scheduled request's next token with SGLang's generation contract.

- A step returns once its engine calls are submitted, without waiting for them.
- A token-output root selects greedy tokens on the device; other sampling and scoring are refused.
- The plugin's result hook publishes each token to SGLang and keeps its HBM value for the next
  decode row, so that row need not upload a token already resident on the device.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, cast, final

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult

import furiosa_opt_engine as engine
from furiosa_opt_sglang.batch import ScheduledBatch
from furiosa_opt_sglang.decoder import RELEASED, Decoder
from furiosa_opt_sglang.generation import sequence
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    from furiosa_opt_sglang.runner import Runner

    # One engine call's output rows, with the (request, row) pair each holds.
    Output = tuple[list[tuple[int, int]], engine.decoder.Submission]

# PyTorch erases element types from tensor list conversion.
integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


@dataclass(frozen=True, slots=True)
class Schedule:
    """Copy scheduler framing and score selection before device execution."""

    inputs: ScheduledBatch
    extend: bool
    logprob: bool
    starts: tuple[int, ...]
    top: tuple[int, ...]
    ids: tuple[tuple[int, ...], ...]
    targets: tuple[tuple[int, ...], ...]

    @property
    def lengths(self) -> tuple[int, ...]:
        return self.inputs.lengths

    @classmethod
    def parse(cls, batch: ScheduleBatch) -> Schedule:
        extend = batch.forward_mode.is_extend()
        if not (extend or batch.forward_mode.is_decode()):
            raise ValueError(f"unsupported forward mode {batch.forward_mode}")
        lengths = batch.extend_lens if extend else [1] * len(batch.reqs)
        inputs = ScheduledBatch.parse(batch.input_ids, lengths, integers(batch.seq_lens))
        sources = batch.encoder_lens_cpu or [0] * len(lengths)
        return cls(
            inputs,
            extend,
            batch.return_logprob,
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
    """A request slot's next token, kept as a row of its device submission."""

    request_id: str
    submission: engine.decoder.Submission
    row: int

    def operand(self) -> tuple[engine.decoder.Submission, int]:
        return self.submission, self.row


@dataclass(frozen=True, slots=True)
class Choice:
    """One scheduled request's sampling state and positions in SGLang's result and token pool."""

    result_row: int
    slot: int
    request_id: str


@final
class Sampled(GenerationBatchResult):
    """One sampled step; its output waits until SGLang processes the result."""

    def __init__(
        self,
        calls: tuple[Output, ...],
        size: int,
        choices: dict[int, Choice],
    ) -> None:
        # SGLang copies and relays these zeros before it processes the step; the decode rows that
        # follow take the selected token on the device.
        super().__init__(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.zeros(size, dtype=torch.int64),
            can_run_cuda_graph=False,
        )
        self.size = size
        self.calls = calls
        self.choices = choices

    def collect(self) -> None:
        """Replace the step's tokens in the result SGLang is about to process, once."""
        if not self.calls:
            return
        ids = torch.zeros(self.size, dtype=torch.int64)
        submissions: list[engine.decoder.Submission] = []
        source_indexes: dict[int, int] = {}
        rows = []
        choices = []
        for kept, submission in self.calls:
            key = id(submission)
            if key not in source_indexes:
                source_indexes[key] = len(submissions)
                submissions.append(submission)
            for row, (request, _) in enumerate(kept):
                choices.append(self.choices[request])
                rows.append((source_indexes[key], row))
        tokens = engine.decoder.read_tokens(submissions, rows)
        for choice, token in zip(choices, tokens, strict=True):
            ids[choice.result_row] = token
        self.next_token_ids = ids
        self.calls = ()


def issue(runner: Runner, model: Model, batch: ScheduleBatch, *, overlap: bool) -> Sampled:
    """Submit the step's engine calls and return its result without waiting for them; with
    `overlap`, SGLang processes the step before this one while the device runs."""
    issued = runner.issued
    # SGLang processes a step before it issues the second one after it, or the next one without
    # overlap, and the plugin's hook publishes its selected tokens as SGLang processes it.
    while len(issued) > (1 if overlap else 0):
        match issued.popleft():
            case Sampled(calls=calls) if calls:
                raise RuntimeError("SGLang processed a step without collecting its tokens")
            case Sampled():
                pass
    schedule = Schedule.parse(batch)
    sampling = batch.sampling_info
    # SGLang fills the step's grammars as it builds a ForwardBatch, which the engine call skips.
    sampling.grammars = [request.grammar for request in batch.reqs] if batch.has_grammar else None
    # SGLang's overlap loop hands the step a copy that holds its penalties; its other loop hands its
    # own, which keeps changing.
    if sampling.penalizer_orchestrator is not None:
        sampling = sampling.copy_for_forward()
    if device_argmax(model, sampling, logprob=schedule.logprob) is None:
        raise NotImplementedError(
            "sampling and scoring read scores the engine's calls do not return"
        )
    selected = runner.selected
    slots = integers(batch.req_pool_indices)
    choices = {
        i: Choice(i, slot, str(request.rid))
        for i, (request, slot) in enumerate(zip(batch.reqs, slots, strict=True))
    }
    # A decoding request's one row is the token its last step selected.
    decode, running = batch.forward_mode.is_decode(), set(batch.decoding_reqs or ())
    feed = {
        i: token.operand()
        for i, request in enumerate(batch.reqs)
        if (decode or request in running)
        and (token := selected.get(slots[i])) is not None
        and token.request_id == str(request.rid)
    }
    outputs = sequence.forward(
        runner, batch, schedule.inputs, keep_all_rows=schedule.logprob, feed=feed
    )
    calls = tuple((kept, tokens) for kept, tokens in outputs if kept)
    # Keep tokens available before SGLang processes this result in its overlap loop.
    for kept, tokens in calls:
        for row, (i, _) in enumerate(kept):
            choice = choices[i]
            selected[choice.slot] = Token(choice.request_id, tokens, row)
    result = Sampled(calls, len(slots), choices)
    issued.append(result)
    return result


def device_argmax(
    model: Model, sampling: SamplingBatchInfo, *, logprob: bool
) -> engine.Decoder | None:
    """The causal model whose device argmax selects the tokens SGLang's sampler would, if any: a
    greedy step without logprobs, penalties, grammar, logit bias or sampling masks."""
    match model:
        case Model(core=Decoder(weights=None)):
            raise RuntimeError(RELEASED)
        case Model(
            core=Decoder(model=engine.Decoder(output=engine.decoder.Output.TOKENS) as causal)
        ):
            pass
        case Model():
            return None
        case _:
            assert_never(model)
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
