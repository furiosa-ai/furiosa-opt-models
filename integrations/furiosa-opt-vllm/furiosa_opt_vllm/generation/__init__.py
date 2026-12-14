"""Select device argmax or vLLM sampling without advancing unscheduled random streams.

A greedy step's tokens stay on the device until vLLM asks for its output, which it does after it
issues the next step: that step takes each token from the device as its input, so the device runs
the two calls back to back. A step of a scored decoder's sampled rows draws their tokens on the
host when the next step's call takes them, just before its launch, or when vLLM asks for its
output, whichever comes first. A speculative step reads its greedy tokens at once, since accepting
its drafts and proposing the next ones take them on the host.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, assert_never, cast, final

import numpy as np
import torch
from typing_extensions import override
from vllm.sampling_params import SamplingType
from vllm.v1.outputs import AsyncModelRunnerOutput, LogprobsTensors, ModelRunnerOutput

from furiosa_opt_vllm import spread
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.device import read_single
from furiosa_opt_vllm.generation import candidates
from furiosa_opt_vllm.rejection import compute_topk_scores
from furiosa_opt_vllm.runner import Argmax, DrawBase, Draws, Logits, Runner, Tokens
from furiosa_opt_vllm.selection import Sampling, Speculation

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.outputs import KVConnectorOutput, LogprobsLists, SamplingMaskLists

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.states import CachedRequestState


@dataclass(frozen=True, slots=True)
class Scored:
    """Rows' vocabulary scores, or their hidden states when a pooler reads them."""

    scores: torch.Tensor


@dataclass(frozen=True, slots=True)
class Sampled:
    """Rows' greedy tokens from the device argmax, before the model call that writes them ends."""

    tokens: engine.HbmTensor


@final
class Drawing:
    """A step's sampled rows of a scored decoder, drawn on the host once a later call or vLLM asks
    for their tokens."""

    def __init__(
        self,
        runner: Runner,
        scores: Mapping[str, tuple[engine.HbmTensor, int]],
        ahead: Mapping[str, list[int]],
    ) -> None:
        self.runner = runner
        self.ids = frozenset(scores) | frozenset(ahead)
        self.scores = scores
        self.ahead = ahead
        self.decided: dict[str, list[int]] | None = None
        self.whole: Whole | None = None
        self.tokens: dict[str, list[int]] | None = None
        self.postponed: set[str] = set()

    def ready(self) -> Mapping[str, list[int]]:
        """The tokens drawn so far: at the first call, each that the rows' candidates decide."""
        if self.tokens is not None:
            return self.tokens
        if self.decided is None:
            decided, self.whole = (
                draw_beside(self.runner, self.scores) if self.scores else ({}, None)
            )
            self.decided = {**self.ahead, **decided}
            self.scores = {}
        return self.decided

    def drawn(self) -> dict[str, list[int]]:
        """Each live request's token, drawn at the first call."""
        if self.tokens is None:
            ready = self.ready()
            self.tokens = {**ready, **(self.whole.drawn() if self.whole is not None else {})}
            self.whole = None
        return self.tokens


@final
class Collected(AsyncModelRunnerOutput):
    """A step's output of device argmax and host draws: its tokens read from the device and drawn
    once vLLM asks for them, or once a later step needs them."""

    def __init__(
        self,
        runner: Runner,
        ids: list[str],
        tokens: Tokens,
        transferred: KVConnectorOutput | None,
    ) -> None:
        self.runner = runner
        self.ids = ids
        self.tokens = tokens
        # The KV connector's report of the step's transfers.
        self.transferred = transferred
        self.output: ModelRunnerOutput | None = None

    @override
    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.transferred

    @override
    def get_output(self) -> ModelRunnerOutput:
        if self.output is None:
            self.output = collect(self.runner, self.ids, self.tokens)
            self.output.kv_connector_output = self.transferred
            self.runner.issued.remove(self)
            self.runner.flush_stores()
        return self.output


def collect(runner: Runner, ids: list[str], tokens: Tokens) -> ModelRunnerOutput:
    """The step's device `tokens` on the host and its draws, reported for the step's requests
    `ids`; a request's selection by a later step stays."""
    if (
        tokens.values
        and chained(runner)
        and runner.cache is not None
        and runner.issued[-1].tokens is tokens
    ):
        decoder = runner.state.model
        if decoder is None:
            raise RuntimeError("a released decoder draws no token")
        decoder.flush(runner.cache)
    host = read_single(tokens.values, wait=tokens.fed) if tokens.values else {}
    if tokens.scores:
        decided = settled(runner, tokens, host)
        if decided:
            host |= decided
    if tokens.drawing is not None:
        host |= tokens.drawing.drawn()
    selecting = runner.selecting
    selecting_get = selecting.get
    for req_id, selected in tokens.values.items():
        held = selecting_get(req_id)
        if isinstance(held, tuple) and held[:2] == selected:
            del selecting[req_id]
    if tokens.drawing is not None:
        for req_id in tokens.drawing.ids:
            if selecting_get(req_id) is tokens.drawing:
                del selecting[req_id]
    empty: list[int] = []
    host_get = host.get
    output = report(runner, {req_id: host_get(req_id, empty) for req_id in ids}, None, None)
    if tokens.drawing is None or not tokens.drawing.postponed:
        return output
    output.__class__ = spread.Postponed
    postponed = cast("spread.Postponed", output)
    postponed.postponed = frozenset(tokens.drawing.postponed)
    return postponed


def settled(runner: Runner, tokens: Tokens, host: Mapping[str, list[int]]) -> dict[str, list[int]]:
    """The token of each live request whose word in `host` the device flagged, decided by the
    engine from the row's whole scores, each call's rows together."""
    requests = runner.requests
    flagged = [req_id for req_id in tokens.scores if req_id in requests and host[req_id][0] < 0]
    if not flagged:
        return {}
    decoder = runner.state.model
    if decoder is None:
        raise RuntimeError("a released decoder decides no token")
    calls: dict[int, tuple[engine.HbmTensor, list[str]]] = {}
    for req_id in flagged:
        scores, _ = tokens.scores[req_id]
        calls.setdefault(id(scores), (scores, []))[1].append(req_id)
    decided: dict[str, list[int]] = {}
    for scores, ids in calls.values():
        rows = [tokens.scores[req_id][1] for req_id in ids]
        for req_id, token in zip(ids, decoder.settle(scores, rows), strict=True):
            decided[req_id] = [token]
    return decided


def draws(runner: Runner) -> bool:
    """Whether the device draws the sampled rows of the runner's decoder."""
    model = runner.model
    return (
        runner.draw != "host"
        and runner.adapters is None
        and isinstance(model, Decoder)
        and model.model is not None
        and getattr(model.model, "draws", False)
    )


def chained(runner: Runner) -> bool:
    """Whether the device decides every row it draws and feeds the next call."""
    return runner.draw == "chained" and draws(runner)


# The least top-p of a sampling the draw's tables hold, and the most banned tokens.
FLOOR: Final = 1 / 256
BANS: Final = 2


def sampling_info(
    runner: Runner, req_id: str, params: SamplingParams, vocabulary: int
) -> tuple[bool, bool, int, list[int]]:
    """Cached `(is_greedy, is_served, top_k, sorted_stop_ids)` for `req_id`'s `params`."""
    held = runner.sampling_info.get(req_id)
    if held is not None and held[0] is params:
        return held[1], held[2], held[3], held[4]
    is_greedy = greedily(runner, req_id, params)
    if params.sampling_type == SamplingType.GREEDY:
        is_served = True
        top_k = 1
    else:
        top_k = params.top_k if 0 < params.top_k < vocabulary else vocabulary
        is_served = (
            0 < params.top_k < vocabulary
            and params.top_p >= FLOOR
            and (not params.min_tokens or len(params.all_stop_token_ids) <= BANS)
        )
    stops = (
        sorted(params.all_stop_token_ids) if params.min_tokens and params.all_stop_token_ids else []
    )
    runner.sampling_info[req_id] = (params, is_greedy, is_served, top_k, stops)
    return is_greedy, is_served, top_k, stops


def served(runner: Runner, req_id: str) -> bool:
    """Whether the draw's tables hold `req_id`'s sampling."""
    params = runner.requests[req_id].sampling_params
    if params is None or params.sampling_type == SamplingType.GREEDY:
        return True
    vocab = runner.vllm_config.model_config.get_vocab_size()
    return sampling_info(runner, req_id, params, vocab)[1]


def fill_sampling(
    runner: Runner,
    candidates_list: Sequence[tuple[Any, str, CachedRequestState, SamplingParams, int, list[int]]],
    out: dict[Any, tuple[float, int, float, list[int], float]],
) -> None:
    """Populate `out` with per-request sampling parameters and uniform draws."""
    issued_vals = [step.tokens.values for step in runner.issued] if runner.issued else ()
    n_issued = len(issued_vals)
    v0 = issued_vals[0] if n_issued == 1 else None
    greedy_type = SamplingType.GREEDY
    empty_banned: list[int] = []
    if all(req.generator is None for _, _, req, _, _, _ in candidates_list):
        uniforms = torch.rand(len(candidates_list), dtype=torch.float64).tolist()
        for (key, req_id, req, params, top_k, stops), uniform in zip(
            candidates_list, uniforms, strict=True
        ):
            index = len(req.output_token_ids)
            if v0 is not None:
                if req_id in v0:
                    index += 1
            elif n_issued:
                for vals in issued_vals:
                    if req_id in vals:
                        index += 1
            banned_ids = stops if index < params.min_tokens else empty_banned
            if params.sampling_type == greedy_type:
                out[key] = (1.0, 1, 1.0, banned_ids, uniform)
            else:
                out[key] = (params.temperature, top_k, params.top_p, banned_ids, uniform)
        return
    draw_base, draws_map = runner.draw_base, runner.draws
    buf: torch.Tensor | None = None
    shared: list[tuple[Any, float, int, float, list[int]]] = []
    for key, req_id, req, params, top_k, stops in candidates_list:
        index = len(req.output_token_ids)
        if v0 is not None:
            if req_id in v0:
                index += 1
        elif n_issued:
            for vals in issued_vals:
                if req_id in vals:
                    index += 1
        banned_ids = stops if index < params.min_tokens else empty_banned
        temp, tk, tp = (
            (1.0, 1, 1.0)
            if params.sampling_type == greedy_type
            else (params.temperature, top_k, params.top_p)
        )
        if (generator := req.generator) is not None:
            if buf is None:
                buf = torch.empty((), dtype=torch.float64)
            base = draw_base.get(req_id)
            if base is None or base.steps >= 256:
                base = DrawBase(generator.get_state(), 0)
                draw_base[req_id] = base
            draws_map.setdefault(req_id, {})[index] = (base.state, base.steps)
            base.steps += 1
            out[key] = (temp, tk, tp, banned_ids, buf.uniform_(generator=generator).item())
        else:
            shared.append((key, temp, tk, tp, banned_ids))
    if shared:
        for (key, temp, tk, tp, banned_ids), uniform in zip(
            shared, torch.rand(len(shared), dtype=torch.float64).tolist(), strict=True
        ):
            out[key] = (temp, tk, tp, banned_ids, uniform)


def samplings(
    runner: Runner, req_ids: Iterable[str]
) -> dict[str, tuple[float, int, float, list[int], float]]:
    """Per-request device sampling parameters and uniform draws for non-greedy requests."""
    vocabulary = runner.vllm_config.model_config.get_vocab_size()
    selected = []
    for req_id in req_ids:
        req = runner.requests[req_id]
        if (params := req.sampling_params) is None:
            continue
        is_greedy, _, top_k, stops = sampling_info(runner, req_id, params, vocabulary)
        if not is_greedy:
            selected.append((req_id, req_id, req, params, top_k, stops))
    found: dict[str, tuple[float, int, float, list[int], float]] = {}
    fill_sampling(runner, selected, found)
    return found


def report(
    runner: Runner,
    sampled: Mapping[str, list[int]],
    logprobs: LogprobsLists | None,
    masks: SamplingMaskLists | None,
) -> ModelRunnerOutput:
    """Report step output in request order; the first token releases completed prompt scores."""
    prompt_logprobs: dict[str, LogprobsTensors | None] = {}
    token_scores: dict[str, torch.Tensor] = {}
    requests_get = runner.requests.get
    has_prompt_lp = bool(runner.prompt_logprobs_reqs)
    has_prompt_scores = bool(runner.prompt_scores)
    for req_id, tokens in sampled.items():
        if (request := requests_get(req_id)) is None:
            continue
        if tokens:
            runner.extend(request, tokens)
            if has_prompt_lp and request.in_progress_prompt_logprobs_cpu is not None:
                prompt_logprobs[req_id] = request.in_progress_prompt_logprobs_cpu
                request.in_progress_prompt_logprobs_cpu = None
                runner.prompt_logprobs_reqs.discard(req_id)
            if has_prompt_scores and (asked := runner.prompt_scores.pop(req_id, None)) is not None:
                token_scores[req_id] = asked.values
    return ModelRunnerOutput(
        req_ids=list(sampled.keys()),
        sampled_token_ids=list(sampled.values()),
        logprobs=logprobs,
        prompt_logprobs_dict=prompt_logprobs,
        prompt_token_id_logprobs_dict=token_scores,
        sampling_masks=masks,
    )


def flush(runner: Runner) -> None:
    """Read every issued step's tokens to the host, for a step that needs them there."""
    for issued in list(runner.issued):
        _ = issued.get_output()


def supported_extras(params: SamplingParams) -> bool:
    """The hand-off roles are consumed by the KV connector before sampling."""
    extras = params.extra_args
    if not extras:
        return True
    if set(extras) != {"kv_transfer_params"}:
        return False
    roles = extras["kv_transfer_params"]
    if isinstance(roles, dict) and set(roles) == {"local_prefill"}:
        return roles["local_prefill"] is True
    return (
        isinstance(roles, dict)
        and set(roles) <= spread.ROLES
        and all(isinstance(role, dict) for role in roles.values())
    )


def greedy(params: SamplingParams) -> bool:
    return (
        params.sampling_type == SamplingType.GREEDY
        and params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.thinking_token_budget is None
        and params.repetition_penalty == 1
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and params.min_tokens == 0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and params.structured_outputs is None
        and params.trace_decode_token_ids is None
        and supported_extras(params)
    )


def greedily(runner: Runner, req_id: str, params: SamplingParams) -> bool:
    """`greedy(params)` of request `req_id`, found once for each parameters object it holds."""
    held = runner.greedy.get(req_id)
    if held is None or held[0] is not params:
        held = runner.greedy[req_id] = (params, greedy(params))
    return held[1]


def drawn(params: SamplingParams) -> bool:
    """Whether the host draws `params`' rows from the scores a scored model's calls return."""
    return (
        params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.thinking_token_budget is None
        and params.repetition_penalty == 1
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and params.min_p == 0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and params.structured_outputs is None
        and params.trace_decode_token_ids is None
        and supported_extras(params)
    )


def sample(
    runner: Runner, grammar_output: GrammarOutput | None
) -> ModelRunnerOutput | AsyncModelRunnerOutput:
    if runner.pending is None:
        raise RuntimeError("execute_model must precede sampling")
    scheduler, outputs = runner.pending
    runner.pending = None
    # As vLLM's runners do, the connector finishes the step's transfers once it is sampled.
    transferred = runner.kv_connector.post_forward(scheduler.finished_req_ids)
    ids = list(runner.input_batch.req_ids)
    logprobs = masks = None
    match outputs:
        case Argmax(values=values, scores=scores):
            match runner.selection:
                case Sampling():
                    tokens = Tokens(
                        {req_id: row for req_id, (row,) in values.items()}, scores=scores
                    )
                    runner.selecting.update(
                        {
                            req_id: (*row, scores[req_id][0]) if req_id in scores else row
                            for req_id, row in tokens.values.items()
                        }
                    )
                    collected = Collected(runner, ids, tokens, transferred)
                    runner.issued.append(collected)
                    return collected
                case Speculation() as speculation:
                    drawn_tokens = speculation.accept(values, runner.input_batch)
                case _:
                    assert_never(runner.selection)
        case Draws(tokens=tokens, scores=scores, drawn=ahead):
            drawing = Drawing(runner, scores, ahead)
            selected = Tokens({req_id: row for req_id, (row,) in tokens.items()}, drawing)
            runner.selecting.update(selected.values)
            runner.selecting.update(dict.fromkeys(drawing.ids, drawing))
            collected = Collected(runner, ids, selected, transferred)
            runner.issued.append(collected)
            return collected
        case Logits(values=values):
            drawn_tokens, logprobs, masks = draw(runner, values, grammar_output)
        case _:
            assert_never(outputs)
    sampled = {req_id: drawn_tokens.get(req_id, []) for req_id in ids}
    output = report(runner, sampled, logprobs, masks)
    output.kv_connector_output = transferred
    runner.selection.propose(
        runner.input_batch, list(sampled.values()), scheduler.num_spec_tokens_to_schedule
    )
    runner.flush_stores()
    return output


def draw(
    runner: Runner,
    values: Mapping[str, list[torch.Tensor]],
    grammar_output: GrammarOutput | None,
) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
    """The tokens vLLM's sampler, or its rejection, draws from the scores `values` of each
    request's sampled rows under the step's grammar."""
    if not values:
        return {}, None, None
    ids = runner.input_batch.req_ids
    vocab = runner.vllm_config.model_config.get_vocab_size()
    scores = [values.get(req_id) or [torch.zeros(vocab)] for req_id in ids]
    row_counts = [len(rows) for rows in scores]
    logits = torch.stack([row for rows in scores for row in rows])
    if grammar_output is not None:
        runner.input_batch.apply_grammar(logits, row_counts, grammar_output)
    match runner.selection:
        case Sampling() as sampling:
            drawn_tokens, logprobs, masks = sampling.sample(
                logits, runner.input_batch, [int(req_id in values) for req_id in ids]
            )
        case Speculation() as speculation:
            drawn_tokens, logprobs = speculation.sample(logits, row_counts, runner.input_batch)
            masks = None
        case _:
            assert_never(runner.selection)
    return (
        {
            req_id: tokens
            for req_id, tokens in zip(ids, drawn_tokens, strict=True)
            if req_id in values
        },
        logprobs,
        masks,
    )


def scores_prompt(runner: Runner, request: CachedRequestState) -> bool:
    """Whether `request` asks for scores of its prompt rows: prompt logprobs, or the logprobs of
    fixed token IDs."""
    return (
        request.in_progress_prompt_logprobs_cpu is not None
        or request.req_id in runner.prompt_scores
    )


def record(
    runner: Runner, request: CachedRequestState, position: int, scores: torch.Tensor
) -> None:
    """Store the scores `request` asks for of prompt row `position` from that row's vocabulary
    `scores`, `[1, vocab]`, in logits or logprobs as vLLM's logprobs mode reports them."""
    mode = runner.vllm_config.model_config.logprobs_mode
    match mode:
        case "raw_logits" | "processed_logits":
            logits_mode = True
        case "raw_logprobs" | "processed_logprobs":
            logits_mode = False
        case _:
            assert_never(mode)
    if (prompt := request.in_progress_prompt_logprobs_cpu) is not None:
        target = torch.tensor([request.get_token_id(position + 1)], dtype=torch.long)
        part = compute_topk_scores(
            scores, prompt.logprobs.shape[1] - 1, target, logits_mode=logits_mode
        )
        _ = prompt.logprob_token_ids[position : position + 1].copy_(part.logprob_token_ids)
        _ = prompt.logprobs[position : position + 1].copy_(part.logprobs)
        _ = prompt.selected_token_ranks[position : position + 1].copy_(part.selected_token_ranks)
    if (asked := runner.prompt_scores.get(request.req_id)) is not None:
        asked.record(position, scores, logits_mode=logits_mode)


def device_argmax(
    runner: Runner, model: engine.Decoder | None, scheduled: Iterable[str]
) -> engine.Decoder | None:
    """`model` when its tokens may replace vLLM's sampler and greedy rejection."""
    unmodified = not runner.input_batch.custom_logitsprocs and all(
        params is not None and greedily(runner, req_id, params)
        for req_id in scheduled
        for params in [runner.requests[req_id].sampling_params]
    )
    return model if runner.pooler is None and unmodified else None


@dataclass(frozen=True, slots=True)
class Whole:
    """Requests' rows drawn from their whole rows on the host, `[rows, vocabulary]`, under their
    parameters, each with its uniform; and flagged device-decide rows."""

    ids: list[str]
    rows: torch.Tensor
    parameters: candidates.Parameters
    uniforms: NDArray[np.float64]
    flagged: tuple[Flagged, ...] = ()

    def drawn(self) -> dict[str, list[int]]:
        """Each request's token."""
        tokens = {
            req_id: tokens for flagged in self.flagged for req_id, tokens in flagged.drawn().items()
        }
        if not self.ids:
            return tokens
        whole = candidates.whole(self.rows, self.parameters).draw(self.uniforms)
        return tokens | {
            req_id: [int(token)] for req_id, token in zip(self.ids, whole, strict=True)
        }


@dataclass(frozen=True, slots=True)
class Flagged:
    """Requests' rows of a call's `output` that a device decide left, drawn on the host."""

    decoder: engine.Decoder
    output: engine.HbmTensor
    ids: list[str]
    rows: list[int]
    found: candidates.Candidates
    parameters: candidates.Parameters
    uniforms: NDArray[np.float64]
    vocabulary: int
    threads: int
    exact: bool

    def drawn(self) -> dict[str, list[int]]:
        """Each request's token."""
        vocabulary = self.vocabulary
        supports = candidates.decide(
            self.found, self.parameters, vocabulary, self.threads, exact=self.exact
        )
        drawn_ids = supports.draw(self.uniforms)
        undecided = np.flatnonzero(supports.counts == 0)
        if len(undecided):
            listed = [self.rows[at] for at in undecided]
            whole = torch.from_numpy(self.decoder.whole(self.output, listed))[:, :vocabulary]
            fallen = candidates.whole(whole, self.parameters.rows(undecided.tolist()))
            drawn_ids[undecided] = fallen.draw(self.uniforms[undecided])
        return {req_id: [int(token)] for req_id, token in zip(self.ids, drawn_ids, strict=True)}


def draw_beside(
    runner: Runner, scores: Mapping[str, tuple[engine.HbmTensor, int]]
) -> tuple[dict[str, list[int]], Whole]:
    """Each live request's token drawn from its row of a call's `scores` with one uniform."""
    decoder = runner.state.model
    if decoder is None:
        raise RuntimeError("a released decoder draws no token")
    vocabulary = runner.vllm_config.model_config.get_vocab_size()
    ids = [req_id for req_id in scores if req_id in runner.requests]
    requests = [runner.requests[req_id] for req_id in ids]
    settings = [
        (1.0, 1, 1.0)
        if params is None or params.sampling_type == SamplingType.GREEDY
        else (
            params.temperature,
            params.top_k if 0 < params.top_k < vocabulary else vocabulary,
            params.top_p,
        )
        for params in (request.sampling_params for request in requests)
    ]
    parameters = candidates.Parameters(
        torch.tensor([temperature for temperature, _, _ in settings], dtype=torch.float32),
        torch.tensor([top_k for _, top_k, _ in settings], dtype=torch.int32),
        torch.tensor([top_p for _, _, top_p in settings], dtype=torch.float32),
        [banned(request) for request in requests],
    )
    uniforms = np.empty(len(ids))
    for at, (req_id, request) in enumerate(zip(ids, requests, strict=True)):
        if (generator := request.generator) is not None:
            position = len(request.output_token_ids)
            runner.draws.setdefault(req_id, {})[position] = generator.get_state()
            uniforms[at] = float(torch.rand((), dtype=torch.float64, generator=generator))
    unseeded = [at for at, request in enumerate(requests) if request.generator is None]
    uniforms[unseeded] = torch.rand(len(unseeded), dtype=torch.float64).numpy()
    drawn_ids = np.full(len(ids), -1, dtype=np.int64)
    calls: dict[int, tuple[engine.HbmTensor, list[int]]] = {}
    for at, req_id in enumerate(ids):
        output, _ = scores[req_id]
        calls.setdefault(id(output), (output, []))[1].append(at)
    left: list[NDArray[np.intp]] = []
    rows_left: list[torch.Tensor] = []
    flagged: list[Flagged] = []
    for output, every in calls.values():
        members = every
        if decoder.decides:
            listed = parameters if len(every) == len(ids) else parameters.rows(every)
            supports = candidates.supported(
                *decoder.supports(
                    output,
                    [scores[ids[at]][1] for at in every],
                    listed.temperature.tolist(),
                    listed.top_k.tolist(),
                    listed.top_p.tolist(),
                    [list(tokens) for tokens in listed.banned],
                ),
                listed,
            )
            drawn_ids[every] = supports.draw(uniforms[every])
            members = np.asarray(every)[supports.counts == 0].tolist()
            if not members:
                continue
            rows = [scores[ids[at]][1] for at in members]
            found = candidates.Candidates(*map(torch.from_numpy, decoder.candidates(output, rows)))
            held = found.decidable(parameters.top_k[members], vocabulary).numpy()
            if held.any():
                kept = np.flatnonzero(held)
                if not held.all():
                    found = candidates.Candidates(
                        found.values[kept], found.tokens[kept], found.bounds[kept]
                    )
                flagged.append(
                    Flagged(
                        decoder,
                        output,
                        [ids[members[at]] for at in kept],
                        [rows[at] for at in kept],
                        found,
                        parameters.rows([members[at] for at in kept]),
                        uniforms[[members[at] for at in kept]],
                        vocabulary,
                        runner.threads,
                        runner.exact,
                    )
                )
            now = np.asarray(members)[~held]
            if len(now):
                listed_now = [scores[ids[at]][1] for at in now]
                whole = torch.from_numpy(decoder.whole(output, listed_now))[:, :vocabulary]
                fallen = candidates.whole(whole, parameters.rows(now.tolist()))
                drawn_ids[now] = fallen.draw(uniforms[now])
            continue
        rows = [scores[ids[at]][1] for at in members]
        found = candidates.Candidates(*map(torch.from_numpy, decoder.candidates(output, rows)))
        supports = candidates.decide(
            found, parameters.rows(members), vocabulary, runner.threads, exact=runner.exact
        )
        drawn_ids[members] = supports.draw(uniforms[members])
        undecided = np.asarray(members)[supports.counts == 0]
        if not len(undecided):
            continue
        rows = [scores[ids[at]][1] for at in undecided]
        whole = torch.from_numpy(decoder.whole(output, rows))[:, :vocabulary]
        held = found.decidable(parameters.top_k[undecided], vocabulary).numpy()
        if not held.all():
            now = undecided[~held]
            fallen = candidates.whole(whole[~held], parameters.rows(now.tolist()))
            drawn_ids[now] = fallen.draw(uniforms[now])
            undecided, whole = undecided[held], whole[held]
        left.append(undecided)
        rows_left.append(whole)
    later = np.concatenate(left) if left else np.zeros(0, dtype=np.intp)
    rest = Whole(
        [ids[at] for at in later],
        rows_left[0]
        if len(rows_left) == 1
        else torch.cat(rows_left or [torch.zeros(0, vocabulary)]),
        parameters.rows(later.tolist()),
        uniforms[later],
        tuple(flagged),
    )
    tokens = {
        req_id: [int(token)] for req_id, token in zip(ids, drawn_ids, strict=True) if token >= 0
    }
    return tokens, rest


def banned(request: CachedRequestState) -> list[int]:
    """The tokens vLLM's min_tokens processor bans in `request`'s next row."""
    params = request.sampling_params
    if params is None or not params.min_tokens:
        return []
    if len(request.output_token_ids) >= params.min_tokens:
        return []
    return sorted(params.all_stop_token_ids)
