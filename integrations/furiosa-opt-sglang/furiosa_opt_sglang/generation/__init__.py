"""Select each scheduled request's next token with SGLang's generation contract.

- A step returns once its engine calls are submitted, without waiting for them.
- A greedy step whose causal model selects tokens on the device (`Sampled`) leaves them there: the
  plugin's hook reads them as SGLang processes the step (`Sampled.collect`), and each request's next
  decode row takes its token on the device, so the next step need not wait for this one.
- Any other step reads its rows' vocabulary scores for SGLang's own logits processor and sampler,
  so it waits for the device. Its tokens are on the host as SGLang's relay expects.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, cast, final

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

import furiosa_opt_engine as engine
from furiosa_opt_engine.batch import Batch
from furiosa_opt_sglang.decoder import RELEASED, Decoder
from furiosa_opt_sglang.generation import scores, sequence
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    from furiosa_opt_sglang.runner import Runner

    # One engine call's output rows, with the (request, row) pair each holds.
    Output = tuple[list[tuple[int, int]], engine.HbmTensor]

# PyTorch erases element types from tensor list conversion.
integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


def parse(batch: ScheduleBatch) -> Batch:
    """The token rows SGLang scheduled, copied before device execution."""
    extend = batch.forward_mode.is_extend()
    if not (extend or batch.forward_mode.is_decode()):
        raise ValueError(f"unsupported forward mode {batch.forward_mode}")
    lengths = batch.extend_lens if extend else [1] * len(batch.reqs)
    return Batch.parse(integers(batch.input_ids), lengths, integers(batch.seq_lens))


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


def issue(
    runner: Runner, model: Model, batch: ScheduleBatch, *, overlap: bool
) -> GenerationBatchResult:
    """Submit the step's engine calls and return its result, which a greedy step does not wait for;
    with `overlap`, SGLang processes the step before this one while the device runs."""
    issued = runner.issued
    # SGLang processes a step before it issues the second one after it, or the next one without
    # overlap, and the plugin's hook collects a greedy step's tokens as SGLang processes it.
    while len(issued) > (1 if overlap else 0):
        match issued.popleft():
            case Sampled(calls=calls) if calls:
                raise RuntimeError("SGLang processed a greedy step without collecting its tokens")
            case _:
                pass
    inputs = parse(batch)
    sampling = batch.sampling_info
    # SGLang fills the step's grammars as it builds a ForwardBatch, which the engine call skips.
    sampling.grammars = [request.grammar for request in batch.reqs] if batch.has_grammar else None
    # SGLang's overlap loop hands the step a copy that holds its penalties; its other loop hands its
    # own, which keeps changing.
    if sampling.penalizer_orchestrator is not None:
        sampling = sampling.copy_for_forward()
    greedy = device_argmax(model, sampling, logprob=batch.return_logprob) is not None
    selected = runner.selected
    slots = integers(batch.req_pool_indices)
    # A decoding request's one row is the token its last step selected.
    decode, running = batch.forward_mode.is_decode(), set(batch.decoding_reqs or ())
    feed = {
        i: token.operand()
        for i, request in enumerate(batch.reqs)
        if (decode or request in running) and (token := selected.get(slots[i])) is not None
    }
    if not greedy:
        result = scored(runner, batch, inputs, feed, overlap=overlap)
        # The rows' next tokens are on the host, where SGLang relays them.
        for slot in slots:
            _ = selected.pop(slot, None)
        issued.append(result)
        return result
    outputs = sequence.forward(runner, batch, inputs, every=False, feed=feed)
    calls = tuple((kept, tokens) for kept, tokens in outputs if kept)
    for kept, tokens in calls:
        selected.update((slots[i], Token(tokens, row)) for row, (i, _) in enumerate(kept))
    result = Sampled(calls, len(slots))
    issued.append(result)
    return result


def scored(
    runner: Runner,
    batch: ScheduleBatch,
    inputs: Batch,
    feed: Mapping[int, engine.HbmTensor],
    *,
    overlap: bool,
) -> GenerationBatchResult:
    """Run the step's engine calls for scores and select its tokens and logprobs with SGLang's
    sampler, as SGLang's own worker does after its model ran."""
    forward = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
    lengths = [len(tokens) for tokens in inputs.tokens]
    every = (
        batch.return_logprob
        and batch.forward_mode.is_extend()
        and scores.every(batch.extend_logprob_start_lens, lengths)
    )
    calls = sequence.forward(runner, batch, inputs, every=every, feed=feed, scores=True)
    rows = scores.Rows(calls, lengths, runner.model_config.vocab_size)
    output = runner.processor.process(rows, forward)
    result = GenerationBatchResult(logits_output=output, can_run_cuda_graph=False)
    if forward.is_prefill_only:
        # A request that generates nothing takes the logprobs alone.
        result.next_token_ids = torch.zeros(len(lengths), dtype=torch.int64)
        if forward.return_logprob and output.next_token_logits is not None:
            runner.compute_logprobs_only(output, forward)
        return result

    def sample() -> GenerationBatchResult:
        result.next_token_ids = runner.sample(output, forward)
        return result

    if overlap and forward.sampling_info.grammars is not None:
        # A grammar masks the scores by the tokens before, which SGLang gives it as it processes
        # the step before this one; it samples this one after that.
        result.delay_sample_func = sample
        return result
    return sample()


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
