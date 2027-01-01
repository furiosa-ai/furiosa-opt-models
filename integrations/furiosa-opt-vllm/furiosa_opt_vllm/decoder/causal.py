"""Generate with the tokens a decoder's calls select; startup and `validate_request` refuse whatever
asks for another distribution.

A step's tokens stay on the device until vLLM asks for its output, which it does after it issues the
next step: that step takes each token from the device as its input, so the device runs the two calls
back to back. A speculative step reads its tokens at once, since accepting its drafts and proposing
the next ones take them on the host.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, final

from typing_extensions import override
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.config.offloading import Preset, preset
from furiosa_opt_vllm.decoder.config.request import drawn, draws, greedy
from furiosa_opt_vllm.decoder.inputs import Draw, Single, State, Step, Token
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.runner import Runner, raise_primary
from furiosa_opt_vllm.decoder.speculative import Speculation

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput


@final
class Causal(Runner):
    """Generate with the tokens the device selects, which a proposer or a draft model extends."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__(vllm_config)
        # The step `execute_model` ran and `sample_tokens` has not collected, and the tokens it
        # selects: one of each request that completes or, with drafts, one more per draft in
        # position order.
        self.pending: tuple[Step, Single | Mapping[str, list[Token]]] | None = None
        # Steps whose tokens vLLM has not collected from the device, oldest first.
        self.issued: list[Collected] = []
        # Whether a request takes the token each call selects: a prefill server's is dropped, so its
        # calls pick it greedily whatever the request asks.
        self.discards: bool = preset(vllm_config) is Preset.PREFILL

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
        # A step in flight for a request vLLM resends carries tokens vLLM drops: read every issued
        # step now, so that they extend the request's earlier state and not the tokens vLLM sends.
        if any(step.selects(req_id) for step in self.issued for req_id in State.resent(scheduler)):
            for step in tuple(self.issued):
                _ = step.get_output()
        return super().execute_model(scheduler)

    @override
    def settle(self) -> None:
        # A bulk copy would contend with the reads of the tokens vLLM waits for.
        if not self.issued:
            super().settle()

    def collected(self, step: Collected) -> None:
        """Drop `step`, whose tokens the host read."""
        self.issued.remove(step)
        self.settle()

    def admit(self, step: Step) -> None:
        """How the device selects each scheduled request's tokens; refuses one whose scores a call
        would have to return."""
        state = step.state
        for req_id in step.scheduler.num_scheduled_tokens:
            if req_id in state.draws:
                continue
            params = state.requests[req_id].sampling_params
            if params is not None and greedy(params):
                draw = None
            elif params is not None and drawn(params) and draws(step.decoder.model.spec):
                draw = None if self.discards else Draw.of(params, state.stream)
            else:
                raise NotImplementedError(
                    "sampling and scoring read scores the engine's calls do not return"
                )
            state.draws[req_id] = draw

    @override
    def forward(self, step: Step) -> None:
        self.admit(step)
        if (steady := step.steady()) is not None:
            self.pending = step, step.repeat(steady)
            return
        step.state.materialize()
        output, kept = step.run()
        if isinstance(self.ready.loaded.selection, Speculation):
            selected: dict[str, list[Token]] = {}
            for row, req_id in enumerate(kept):
                selected.setdefault(req_id, []).append(Token(output, row))
            self.pending = step, selected
        else:
            # Without drafts, each request selects at most one token a step.
            self.pending = step, Single(output, {req_id: row for row, req_id in enumerate(kept)})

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
        selection = ready.loaded.selection
        if isinstance(selected, Single):
            if state.single is not None and state.single.rows is not selected.rows:
                # The last step's output still holds the token of a request only it ran.
                state.materialize()
            state.single = selected
            collected = Collected(state, device, selected, transferred, self.collected)
            self.issued.append(collected)
            return collected
        assert isinstance(selection, Speculation)
        try:
            accepted = selection.accept(selected, state.batch, device)
        except RuntimeError as exc:
            raise_primary(device, exc)
        sampled = {req_id: accepted.get(req_id, []) for req_id in state.batch.req_ids}
        output = state.report(sampled)
        output.kv_connector_output = transferred
        selection.propose(
            state.batch, list(sampled.values()), scheduler.num_spec_tokens_to_schedule
        )
        self.settle()
        return output


@final
class Collected(AsyncModelRunnerOutput):
    """The output of a step whose call selects its tokens: `single`, read once vLLM asks for them,
    or once a later step needs them on the host. `collected` hears of the read."""

    def __init__(
        self,
        state: State,
        device: engine.Device,
        single: Single,
        transferred: KVConnectorOutput | None,
        collected: Callable[[Collected], None],
    ) -> None:
        self.state = state
        self.device = device
        self.ids = list(state.batch.req_ids)
        self.single: Single | None = single
        # The KV connector's report of the step's transfers.
        self.transferred = transferred
        self.collected = collected
        self.output: ModelRunnerOutput | None = None
        # Queued right behind the step's call, so that a read waits for this step alone and not for
        # a later one already queued on the device.
        try:
            self.host: engine.Tensor[engine.host.Dram] | None = single.output.to_host(device)
        except RuntimeError as exc:
            raise_primary(device, exc)

    def selects(self, req_id: str) -> bool:
        """Whether the step selects `req_id`'s next token."""
        return self.single is not None and req_id in self.single.rows

    @override
    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.transferred

    @override
    def get_output(self) -> ModelRunnerOutput:
        if self.output is None:
            assert self.single is not None and self.host is not None
            state, single, selecting = self.state, self.single, self.state.selecting
            if state.single is single:
                state.single = None
            try:
                values = self.host.numpy().tolist()
            except RuntimeError as exc:
                raise_primary(self.device, exc)
            for req_id in single.rows.keys() & selecting.keys():
                # A request's selection by a later step stays.
                if selecting[req_id].output is single.output:
                    del selecting[req_id]
            # The device's copy of the tokens goes with the last step that takes them.
            self.single = self.host = None
            self.output = state.report(
                {
                    req_id: [values[single.rows[req_id]]] if req_id in single.rows else []
                    for req_id in self.ids
                }
            )
            self.output.kv_connector_output = self.transferred
            self.collected(self)
        return self.output
