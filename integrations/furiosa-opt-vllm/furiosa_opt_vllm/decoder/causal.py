"""Generate with the greedy tokens a decoder's calls select; startup and `validate_request` refuse
whatever asks for another distribution.

A greedy step's tokens stay on the device until vLLM asks for its output, which it does after it
issues the next step: that step takes each token from the device as its input, so the device runs
the two calls back to back. A speculative step reads its greedy tokens at once, since accepting its
drafts and proposing the next ones take them on the host.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, final

from typing_extensions import override
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.inputs import State, Step, Token
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.runner import Runner
from furiosa_opt_vllm.decoder.speculative import Speculation

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput


@final
class Causal(Runner):
    """Generate with the device argmax, whose tokens a proposer or a draft model extends."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__(vllm_config)
        # The step `execute_model` ran and `sample_tokens` has not collected, and the tokens it
        # selects of each request that completes, in position order: one, and one more per
        # scheduled draft.
        self.pending: tuple[Step, Mapping[str, list[Token]]] | None = None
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
        if any(not step.tokens.keys().isdisjoint(State.resent(scheduler)) for step in self.issued):
            for step in self.issued:
                _ = step.get_output()
        return super().execute_model(scheduler)

    @override
    def forward(self, step: Step) -> None:
        output, kept = step.run()
        selected: dict[str, list[Token]] = {}
        for row, req_id in enumerate(kept):
            selected.setdefault(req_id, []).append(Token(output, row))
        self.pending = step, selected

    def sample_tokens(
        self, _grammar: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if self.pending is None:
            raise RuntimeError("execute_model must precede sampling")
        (step, selected), self.pending = self.pending, None
        state, scheduler, device = step.state, step.scheduler, step.decoder.device
        # As vLLM's runners do, the connector finishes the step's transfers once it is sampled.
        ready = self.ready
        transferred = ready.connector.post_forward(scheduler.finished_req_ids)
        ids, selection = list(state.batch.req_ids), ready.loaded.selection
        if not isinstance(selection, Speculation):
            # A request's one row selects its next token, which the next call may take on the
            # device.
            tokens = {req_id: token for req_id, (token,) in selected.items()}
            state.selecting.update(tokens)
            collected = Collected(state, device, ids, tokens, transferred)
            self.issued.append(collected)
            return collected
        accepted = selection.accept(selected, state.batch, device)
        sampled = {req_id: accepted.get(req_id, []) for req_id in ids}
        output = state.report(sampled)
        output.kv_connector_output = transferred
        selection.propose(
            state.batch, list(sampled.values()), scheduler.num_spec_tokens_to_schedule
        )
        return output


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
    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.transferred

    @override
    def get_output(self) -> ModelRunnerOutput:
        if self.output is None:
            selecting = self.state.selecting
            host = Token.read(
                {req_id: [token] for req_id, token in self.tokens.items()}, self.device
            )
            for req_id, token in self.tokens.items():
                # A request's selection by a later step stays.
                if selecting.get(req_id) == token:
                    del selecting[req_id]
            self.tokens = {}
            self.output = self.state.report({req_id: host.get(req_id, []) for req_id in self.ids})
            self.output.kv_connector_output = self.transferred
        return self.output
