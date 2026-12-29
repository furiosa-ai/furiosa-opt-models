"""Generate with a decoder's greedy tokens, or with vLLM's sampler on the host.

A greedy step's tokens stay on the device until vLLM asks for its output, which it does after it
issues the next step: that step takes each token from the device as its input, so the device runs
the two calls back to back. A speculative step reads its greedy tokens at once, since accepting its
drafts and proposing the next ones take them on the host.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never, final

import torch
from typing_extensions import override
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.sample.logits_processor import BUILTIN_LOGITS_PROCESSORS
from vllm.v1.structured_output.utils import apply_grammar_bitmask

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.contracts import greedy
from furiosa_opt_vllm.decoder.rejection import Speculation
from furiosa_opt_vllm.decoder.runner import Runner
from furiosa_opt_vllm.decoder.sampling import Sampling
from furiosa_opt_vllm.decoder.state import resends
from furiosa_opt_vllm.decoder.tokens import Token, read

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput, LogprobsLists, SamplingMaskLists

    from furiosa_opt_vllm.decoder.model import Decoder
    from furiosa_opt_vllm.decoder.state import State
    from furiosa_opt_vllm.decoder.step import Step


@dataclass(frozen=True, slots=True)
class Argmax:
    """The device argmax token of each completed request's sampled rows, in position order: one
    row, and one more per scheduled draft."""

    values: Mapping[str, list[Token]]


@dataclass(frozen=True, slots=True)
class Logits:
    """The vocabulary scores `[vocab]` of each completed request's sampled rows, in position
    order: one row, and one more per scheduled draft."""

    values: Mapping[str, list[torch.Tensor]]


@final
@dataclass(eq=False, slots=True)
class Collected(AsyncModelRunnerOutput):
    """A greedy step's output: its `tokens`, by request, read from the device once vLLM asks for
    them, or once a later step needs them on the host."""

    state: State
    device: engine.Device
    ids: list[str]
    tokens: Mapping[str, Token]
    # The KV connector's report of the step's transfers.
    transferred: KVConnectorOutput | None
    output: ModelRunnerOutput | None = field(default=None, init=False)

    @override
    def get_output(self) -> ModelRunnerOutput:
        if self.output is None:
            selecting = self.state.selecting
            host = read({req_id: [token] for req_id, token in self.tokens.items()}, self.device)
            for req_id, token in self.tokens.items():
                # A request's selection by a later step stays.
                if selecting.get(req_id) == token:
                    del selecting[req_id]
            self.tokens = {}
            self.output = self.state.report({req_id: host.get(req_id, []) for req_id in self.ids})
            self.output.kv_connector_output = self.transferred
        return self.output


@final
class Causal(Runner):
    """Generate with the device argmax, or vLLM's sampler, without advancing unscheduled random
    streams."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__(vllm_config)
        # The step `execute_model` ran and `sample_tokens` has not sampled.
        self.pending: tuple[Step, Argmax | Logits] | None = None
        # Greedy steps whose output vLLM may not have collected, oldest first.
        self.issued: list[Collected] = []

    @override
    def check(self, decoder: Decoder) -> None:
        match decoder.model:
            case engine.CausalLM():
                pass
            case engine.Decoder():
                raise ValueError("the checkpoint has no output head")
            case engine.Classifier():
                raise ValueError("a sequence score head requires vLLM classification conversion")

    @override
    def execute_model(self, scheduler: SchedulerOutput) -> ModelRunnerOutput | None:
        if self.pending is not None:
            raise RuntimeError("sample_tokens must collect the previous execution")
        self.issued = [step for step in self.issued if step.output is None]
        # A step in flight for a request vLLM resends carries tokens vLLM drops: read every issued
        # step now, so that they extend the request's earlier state and not the tokens vLLM sends.
        if any(not step.tokens.keys().isdisjoint(resends(scheduler)) for step in self.issued):
            for step in self.issued:
                _ = step.get_output()
        return super().execute_model(scheduler)

    @override
    def forward(self, step: Step) -> None:
        state = step.state
        # The device's tokens replace vLLM's sampler and greedy rejection for an unmodified
        # distribution.
        unmodified = all(
            type(processor) in BUILTIN_LOGITS_PROCESSORS
            for processor in state.batch.logitsprocs.all
        ) and all(
            (params := state.requests[req_id].sampling_params) is not None and greedy(params)
            for req_id in step.scheduler.num_scheduled_tokens
        )
        sampled: dict[str, list[Token]] = {}
        for rows in step.calls():
            complete = step.completes(rows)
            if any(state.scores_prompt(state.requests[req_id]) for req_id in rows.ids) or (
                any(complete) and not unmodified
            ):
                raise NotImplementedError(
                    "sampling and scoring read scores the engine's calls do not return"
                )
            output = step.run(rows, complete)
            selecting = (req_id for req_id, last in zip(rows.ids, complete, strict=True) if last)
            # Every completed row's token stays on the device.
            for row, req_id in enumerate(selecting):
                sampled.setdefault(req_id, []).append(Token(output, row))
        self.pending = step, Argmax(sampled) if unmodified else Logits({})

    @override
    def sample_tokens(
        self, grammar: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if self.pending is None:
            raise RuntimeError("execute_model must precede sampling")
        (step, outputs), self.pending = self.pending, None
        state, scheduler, device = step.state, step.scheduler, step.decoder.device
        # As vLLM's runners do, the connector finishes the step's transfers once it is sampled.
        transferred = self.kv_connector.post_forward(scheduler.finished_req_ids)
        ids = list(state.batch.req_ids)
        logprobs = masks = None
        match outputs, self.selection:
            case Argmax(values=values), Speculation() as speculation:
                drawn = speculation.accept(values, state.batch, device)
            case Argmax(values=values), _:
                # A request's one sampled row selects its next token, which the next call may take
                # on the device.
                tokens = {req_id: row for req_id, (row,) in values.items()}
                state.selecting.update(tokens)
                collected = Collected(state, device, ids, tokens, transferred)
                self.issued.append(collected)
                return collected
            case Logits(values=values), _:
                drawn, logprobs, masks = self.draw(state, values, scheduler, grammar)
        sampled = {req_id: drawn.get(req_id, []) for req_id in ids}
        output = state.report(sampled, logprobs, masks)
        output.kv_connector_output = transferred
        if isinstance(self.selection, Speculation):
            self.selection.propose(
                state.batch, list(sampled.values()), scheduler.num_spec_tokens_to_schedule
            )
        return output

    def draw(
        self,
        state: State,
        values: Mapping[str, list[torch.Tensor]],
        scheduler: SchedulerOutput,
        grammar: GrammarOutput | None,
    ) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """The tokens vLLM's sampler, or its rejection, draws from the scores `values` of each
        request's sampled rows under the step's grammar, the logprobs of every batch row, and its
        supports when vLLM asks for sampling masks."""
        if not values:
            return {}, None, None
        batch, ids = state.batch, state.batch.req_ids
        # The sampler draws for every batch row: a request without sampled rows takes a zero row,
        # made only for it.
        scores = [values.get(req_id) or [torch.zeros(batch.vocab_size)] for req_id in ids]
        logits = torch.stack([row for rows in scores for row in rows])
        if grammar is not None:
            apply_grammar_bitmask(scheduler, grammar, batch, logits)
        sampled = {row for row, req_id in enumerate(ids) if req_id in values}
        streams = {row: generator.get_state() for row, generator in batch.generators.items()}
        for row in streams.keys() & sampled:
            position = len(state.requests[ids[row]].output_token_ids)
            state.draws.setdefault(ids[row], {})[position] = streams[row]
        masks = None
        match self.selection:
            case Sampling() as sampling:
                asked = self.vllm_config.model_config.return_sampling_mask
                drawn, logprobs, masks = sampling.sample(logits, state, sampled, masks=asked)
            case Speculation() as speculation:
                # vLLM serves neither trace replay nor sampling masks with speculative decoding.
                drawn, logprobs = speculation.sample(logits, [len(rows) for rows in scores], batch)
            case None:
                raise RuntimeError("load_model must precede sampling")
            case _:
                assert_never(self.selection)
        # An idle row's draw does not advance its request's random stream.
        for row in streams.keys() - sampled:
            _ = batch.generators[row].set_state(streams[row])
        return {ids[row]: drawn[row] for row in sampled}, logprobs, masks
