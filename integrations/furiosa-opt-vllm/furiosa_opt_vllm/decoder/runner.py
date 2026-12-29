"""The runners of a decoder: `Causal` generates with its greedy tokens, `Pooling` pools the hidden
rows or label scores its calls return.

- vLLM's sleep mode on the engine: releasing device memory drops what holds it, and waking loads or
  allocates it again. Level 1 keeps the weights staged in host memory and wakes to them; level 2 and
  `release` drop them, and waking reads the checkpoint's files. Waking restores one tag after
  another, each awake once restored, so a retry after a failure restores only what still sleeps.
- A greedy step's tokens stay on the device until vLLM asks for its output, which it does after it
  issues the next step: that step takes each token from the device as its input, so the device runs
  the two calls back to back. A speculative step reads its greedy tokens at once, since accepting
  its drafts and proposing the next ones take them on the host.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, assert_never, cast, final

import numpy as np
import torch
from typing_extensions import override
from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.sample.logits_processor import BUILTIN_LOGITS_PROCESSORS, build_logitsprocs
from vllm.v1.sample.sampler import Sampler
from vllm.v1.structured_output.utils import apply_grammar_bitmask
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR, get_kv_connector
from vllm.v1.worker.gpu_input_batch import InputBatch

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder import cache, lora
from furiosa_opt_vllm.decoder.admit import Section, greedy, speculative
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.offload import RNGDOffloadingConnector
from furiosa_opt_vllm.decoder.sampling import Replay, Sampling, Speculation, choose
from furiosa_opt_vllm.decoder.step import Step, Token, read, update

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.pooler.abstract import Pooler
    from vllm.tasks import PoolingTask
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.outputs import (
        KVConnectorOutput,
        LogprobsLists,
        LogprobsTensors,
        PoolerOutput,
        SamplingMaskLists,
    )
    from vllm.v1.worker.gpu.kv_connector import KVConnector
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    from furiosa_opt_vllm.decoder.admit import Speculative
    from furiosa_opt_vllm.decoder.step import TokenScores

# The memory vLLM's sleep mode releases, by the tag vLLM names it with.
Tag: TypeAlias = Literal["weights", "kv_cache"]
# In the order waking restores it; releasing goes the other way, so a cache that was never
# allocated is refused before the weights leave.
TAGS: Final[tuple[Tag, ...]] = ("weights", "kv_cache")

TASKS: Final[tuple[PoolingTask, ...]] = ("embed", "classify", "token_embed", "token_classify")


class Runner:
    """A loaded decoder, its caches and the state of the requests vLLM schedules on it."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config: VllmConfig = vllm_config
        # The speculative method the platform admitted before the runner starts.
        self.speculative: Speculative | None = speculative(vllm_config, Section.parse(vllm_config))
        self.model: Decoder | None = None
        # One for each cache spec of the decoder, whose blocks a request's block tables name in
        # order; none before vLLM sizes them, and while sleep mode released them.
        self.caches: list[engine.decoder.Cache] = []
        # The blocks vLLM sized each cache to, which waking allocates again.
        self.blocks: int = 0
        # The memory sleep mode released.
        self.asleep: set[Tag] = set()
        # vLLM's driver of the KV connector around each step, which does nothing without one.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR
        # The LoRA adapters vLLM loads, when it enables LoRA.
        self.adapters: lora.Adapters | None = None
        self.requests: dict[str, CachedRequestState] = {}
        # req_id -> the logprobs of fixed token IDs the request asks for at its prompt rows.
        self.prompt_scores: dict[str, TokenScores] = {}
        self.draws: dict[str, dict[int, torch.Tensor]] = {}
        # Greedy steps whose output vLLM has not collected, oldest first.
        self.issued: list[Collected] = []
        # req_id -> the uncollected output that selects the request's next token, and its row.
        self.selecting: dict[str, Token] = {}
        # Chosen once the target loads, since a draft model loads beside it.
        self.selection: Sampling | Speculation
        self.input_batch: InputBatch

    @property
    def decoder(self) -> Decoder:
        if self.model is None:
            raise RuntimeError("load_model must precede every use of the model")
        return self.model

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        """Load the decoder vLLM's model config names, and a draft model beside it."""
        if load_dummy_weights:
            raise ValueError("the backend loads checkpoint parameters")
        config = self.vllm_config
        decoder = Decoder.load(config)
        self.check(decoder)
        limits = decoder.model.spec
        for spec in limits.cache:
            if (
                isinstance(spec, engine.decoder.cache.Spec.Paged)
                and spec.block_size != config.cache_config.block_size
            ):
                raise ValueError(f"the compiled cache uses block_size={spec.block_size}")
        if config.lora_config is not None:
            assert limits.adapters is not None, "a load for adapters selects a model that runs them"
            positions = config.model_config.max_model_len
            self.adapters = lora.Adapters(
                config.lora_config, decoder.model, decoder.device, positions
            )
        self.model = decoder
        self.selection = choose(config, self.speculative, decoder, self.requests)

    def check(self, decoder: Decoder) -> None:
        """Refuse a `decoder` whose calls do not return what this runner reads."""
        raise NotImplementedError

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return cache.describe(self.vllm_config, self.decoder)

    def available_memory(self) -> int:
        device, config = self.decoder.device, self.vllm_config.cache_config
        # A call allocates its buffers as it runs, from the memory the caches leave free.
        memory = config.kv_cache_memory_bytes
        if memory is None:
            memory = cache.budget(device, config.gpu_memory_utilization)
        elif memory > device.available:
            raise ValueError("requested KV memory exceeds available memory")
        caches = self.decoder.model.spec.cache
        size = cache.block_bytes(caches)
        return self.selection.capacity(cache.fit(caches, memory), size) * size

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        settings, scheduler = self.vllm_config.model_config, self.vllm_config.scheduler_config
        blocks = [group.kv_cache_spec.block_size for group in config.kv_cache_groups]
        batch = InputBatch(
            max_num_reqs=scheduler.max_num_seqs,
            max_model_len=settings.max_model_len,
            max_num_batched_tokens=scheduler.max_num_batched_tokens,
            device=torch.device("cpu"),
            vocab_size=settings.get_vocab_size(),
            block_sizes=blocks,
            kernel_block_sizes=blocks,
            max_num_blocks_per_req=[-(-settings.max_model_len // block) for block in blocks],
            logitsprocs=build_logitsprocs(
                self.vllm_config,
                torch.device("cpu"),
                False,
                False,
                custom_logitsprocs=settings.logits_processors or (),
            ),
            logitsprocs_need_output_token_ids=True,
            is_pooling_model=settings.runner_type == "pooling",
            reasoning_config=self.vllm_config.reasoning_config,
            num_spec_tokens=self.vllm_config.num_speculative_tokens,
        )
        self.caches = cache.allocate(self.vllm_config, self.decoder, config)
        self.input_batch, self.blocks = batch, config.num_blocks
        self.selection.allocate(self.blocks, self.requests)
        if has_kv_transfer_group():
            connector = get_kv_transfer_group()
            # The platform admits only the offloading connector, for a decoder whose layers share
            # one cache.
            assert isinstance(connector, RNGDOffloadingConnector)
            (offloaded,) = self.caches
            connector.register(offloaded, self.decoder.device)
            # vLLM's attention layers, which the engine replaces, hold no cache tensors to register.
            self.kv_connector = get_kv_connector(self.vllm_config, {})

    def execute_model(self, scheduler: SchedulerOutput) -> ModelRunnerOutput | None:
        if self.model is None:
            raise RuntimeError("load_model must precede execution")
        update(self, scheduler)
        if not scheduler.num_scheduled_tokens:
            return self.kv_connector.no_forward(scheduler)
        self.kv_connector.pre_forward(scheduler)
        output = self.forward(scheduler)
        self.kv_connector.finish_forward()
        if output is None:
            # Sampling reports the step's transfers with its tokens.
            return None
        transferred = self.kv_connector.post_forward(scheduler.finished_req_ids)
        return output if transferred is None else replace(output, kv_connector_output=transferred)

    def forward(self, scheduler: SchedulerOutput) -> ModelRunnerOutput | None:
        """Run the scheduled rows, and return the step's output unless `sample_tokens` does."""
        raise NotImplementedError

    def sample_tokens(
        self, grammar: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        raise RuntimeError("a pooling step samples nothing")

    def extend(self, request: CachedRequestState, tokens: Sequence[int]) -> None:
        """Append `tokens` to `request`'s output and, while vLLM's batch holds the request, to its
        row there, which the proposers read; the batch copies earlier tokens when it admits one."""
        if (index := self.input_batch.req_id_to_index.get(request.req_id)) is not None:
            start = request.num_tokens
            self.input_batch.token_ids_cpu[index, start : start + len(tokens)] = tokens
            self.input_batch.num_tokens_no_spec[index] = start + len(tokens)
        request.output_token_ids.extend(tokens)

    def acknowledge(self, request: CachedRequestState, count: int) -> None:
        """Restore dropped draws and forget states before the scheduler's confirmed output."""
        states = self.draws.get(request.req_id, {})
        if count < len(request.output_token_ids) and request.generator is not None:
            if (state := states.get(count)) is not None:
                _ = request.generator.set_state(state)
        remaining = {position: state for position, state in states.items() if position >= count}
        if remaining:
            self.draws[request.req_id] = remaining
        else:
            self.draws.pop(request.req_id, None)

    def synchronize(self) -> None:
        """Wait for the calls of the target and its draft model to end."""
        self.decoder.device.synchronize()
        if (draft := self.selection.drafter) is not None:
            draft.decoder.device.synchronize()

    def sleep(self, level: int) -> None:
        """Release the weights and the KV cache; level 1 keeps the weights in host memory."""
        self.release(TAGS, keep=level == 1)

    def release(self, tags: Collection[str], *, keep: bool = False) -> None:
        """Release the device memory of the awake `tags`, a draft model's along with the target's;
        `keep` leaves the weights staged in host memory."""
        if not self.vllm_config.model_config.enable_sleep_mode:
            raise Refused(
                "enable_sleep_mode",
                "sleeps only with enable_sleep_mode, which keeps the weights in host memory for "
                "level 1",
            )
        served, draft = self.decoder, self.selection.drafter
        self.synchronize()
        for tag in reversed(TAGS):
            if tag not in tags or tag in self.asleep:
                continue
            match tag:
                case "weights":
                    self.model = served.released(keep=keep)
                    if draft is not None:
                        draft.decoder = draft.decoder.released(keep=keep)
                case "kv_cache":
                    if not self.caches:
                        raise RuntimeError("initialize_kv_cache must precede sleep mode")
                    self.caches = []
                    if draft is not None:
                        draft.session = None
            self.asleep.add(tag)

    def wake_up(self, tags: Collection[str] | None) -> None:
        """Restore the memory of the sleeping `tags`, or of every sleeping tag."""
        draft = self.selection.drafter
        for tag in TAGS:
            if tag not in self.asleep or (tags is not None and tag not in tags):
                continue
            match tag:
                case "weights":
                    woken = self.decoder.woken()
                    if draft is not None:
                        draft.decoder = draft.decoder.woken()
                    self.model = woken
                case "kv_cache":
                    device, specs = self.decoder.device, self.decoder.model.spec.cache
                    self.caches = [
                        engine.decoder.Cache(spec, device, self.blocks) for spec in specs
                    ]
                    try:
                        self.selection.allocate(self.blocks, self.requests)
                    except Exception:
                        self.caches = []
                        raise
            self.asleep.remove(tag)
        self.synchronize()

    def reload(self) -> None:
        """Load the awake weights, a draft model's with the target's, again from the checkpoints'
        files, into the device memory the served ones free first.

        Files that cannot be opened keep the served weights. A failed load leaves none on the
        device, and the decoders the ones they staged. The draft cache's held prefixes were computed
        by the replaced weights, so drafting starts over from each request's first token."""
        if "weights" in self.asleep:
            raise RuntimeError("reload_weights requires awake weights; wake them up first")
        served, draft = self.decoder, self.selection.drafter
        staged = self.vllm_config.model_config.enable_sleep_mode
        source = served.reopened()
        draft_source = None if draft is None else draft.decoder.reopened()
        # The load takes the served weights' memory: their calls end (vLLM does not pause its steps
        # for reload_weights), then their last reference drops.
        self.synchronize()
        self.model = released = served.released(keep=True)
        del served
        if draft is not None:
            draft.decoder = draft.decoder.released(keep=True)
            if draft.session is not None:
                draft.session.reset()
        loaded = released.placed(source, staged=staged)
        if draft is not None and draft_source is not None:
            try:
                draft.decoder = draft.decoder.placed(draft_source, staged=staged)
            except BaseException:
                # The target's new weights leave with the draft's.
                del loaded
                raise
        self.model = loaded


@dataclass(frozen=True, slots=True)
class Argmax:
    """The device argmax token of each completed request's sampled rows, in position order: one
    row, and one more per scheduled draft; each is the output of the call that writes it and its
    row there."""

    values: Mapping[str, list[Token]]


@dataclass(frozen=True, slots=True)
class Logits:
    """The vocabulary scores `[vocab]` of each completed request's sampled rows, in position
    order: one row, and one more per scheduled draft."""

    values: Mapping[str, list[torch.Tensor]]


@final
class Collected(AsyncModelRunnerOutput):
    """A greedy step's output: its `tokens`, by request, read from the device once vLLM asks for
    them, or once a later step needs them on the host."""

    def __init__(
        self,
        runner: Causal,
        ids: list[str],
        tokens: Mapping[str, Token],
        transferred: KVConnectorOutput | None,
    ) -> None:
        self.runner = runner
        self.ids = ids
        self.tokens = tokens
        # The KV connector's report of the step's transfers.
        self.transferred = transferred
        self.output: ModelRunnerOutput | None = None

    @override
    def get_output(self) -> ModelRunnerOutput:
        if self.output is None:
            runner = self.runner
            selected = {req_id: [token] for req_id, token in self.tokens.items()}
            host = read(selected, runner.decoder.device)
            for req_id, token in self.tokens.items():
                # A request's selection by a later step stays.
                if runner.selecting.get(req_id) == token:
                    del runner.selecting[req_id]
            sampled = {req_id: host.get(req_id, []) for req_id in self.ids}
            self.output = runner.report(sampled, None, None)
            self.output.kv_connector_output = self.transferred
            runner.issued.remove(self)
        return self.output


@final
class Causal(Runner):
    """Generate with the device argmax, or vLLM's sampler, without advancing unscheduled random
    streams."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__(vllm_config)
        self.pending: tuple[SchedulerOutput, Argmax | Logits] | None = None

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
        return super().execute_model(scheduler)

    @override
    def forward(self, scheduler: SchedulerOutput) -> None:
        step = Step(self, scheduler)
        # The device's tokens replace vLLM's sampler and greedy rejection for an unmodified
        # distribution.
        unmodified = all(
            type(processor) in BUILTIN_LOGITS_PROCESSORS
            for processor in self.input_batch.logitsprocs.all
        ) and all(
            request.sampling_params is not None and greedy(request.sampling_params)
            for request in step.requests.values()
        )
        sampled: dict[str, list[Token]] = {}
        for rows in step.calls():
            complete = step.completes(rows)
            if any(self.scores_prompt(step.requests[req_id]) for req_id in rows.ids) or (
                any(complete) and not unmodified
            ):
                raise NotImplementedError(
                    "sampling and scoring read scores the engine's calls do not return"
                )
            tokens = step.run(rows, complete)
            selecting = (req_id for req_id, last in zip(rows.ids, complete, strict=True) if last)
            # Every completed row's token stays on the device.
            for index, req_id in enumerate(selecting):
                sampled.setdefault(req_id, []).append(Token(tokens, index))
        self.pending = scheduler, Argmax(sampled) if unmodified else Logits({})

    @override
    def sample_tokens(
        self, grammar: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if self.pending is None:
            raise RuntimeError("execute_model must precede sampling")
        scheduler, outputs = self.pending
        self.pending = None
        # As vLLM's runners do, the connector finishes the step's transfers once it is sampled.
        transferred = self.kv_connector.post_forward(scheduler.finished_req_ids)
        ids = list(self.input_batch.req_ids)
        logprobs = masks = None
        match outputs, self.selection:
            case Argmax(values=values), Sampling():
                # A request's one sampled row selects its next token, which the next call may take
                # on the device.
                tokens = {req_id: row for req_id, (row,) in values.items()}
                self.selecting.update(tokens)
                collected = Collected(self, ids, tokens, transferred)
                self.issued.append(collected)
                return collected
            case Argmax(values=values), Speculation() as speculation:
                drawn = speculation.accept(values, self.input_batch, self.decoder.device)
            case Logits(values=values), _:
                drawn, logprobs, masks = self.draw(values, scheduler, grammar)
        sampled = {req_id: drawn.get(req_id, []) for req_id in ids}
        output = self.report(sampled, logprobs, masks)
        output.kv_connector_output = transferred
        self.selection.propose(
            self.input_batch, list(sampled.values()), scheduler.num_spec_tokens_to_schedule
        )
        return output

    def report(
        self,
        sampled: Mapping[str, list[int]],
        logprobs: LogprobsLists | None,
        masks: SamplingMaskLists | None,
    ) -> ModelRunnerOutput:
        """Report step output in request order; the first token releases completed prompt scores."""
        prompt_logprobs: dict[str, LogprobsTensors | None] = {}
        token_scores: dict[str, torch.Tensor] = {}
        for req_id, tokens in sampled.items():
            # A finished request's state is gone; a live one's output grows in step order.
            if (request := self.requests.get(req_id)) is None:
                continue
            self.extend(request, tokens)
            if tokens and request.in_progress_prompt_logprobs_cpu is not None:
                prompt_logprobs[req_id] = request.in_progress_prompt_logprobs_cpu
                request.in_progress_prompt_logprobs_cpu = None
            if tokens and (asked := self.prompt_scores.pop(req_id, None)) is not None:
                token_scores[req_id] = asked.values
        return ModelRunnerOutput(
            req_ids=list(sampled),
            req_id_to_index={req_id: index for index, req_id in enumerate(sampled)},
            sampled_token_ids=list(sampled.values()),
            logprobs=logprobs,
            prompt_logprobs_dict=prompt_logprobs,
            prompt_token_id_logprobs_dict=token_scores,
            sampling_masks=masks,
        )

    def draw(
        self,
        values: Mapping[str, list[torch.Tensor]],
        scheduler: SchedulerOutput,
        grammar: GrammarOutput | None,
    ) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """The tokens vLLM's sampler, or its rejection, draws from the scores `values` of each
        request's sampled rows under the step's grammar, the logprobs of every batch row, and its
        supports when vLLM asks for sampling masks."""
        if not values:
            return {}, None, None
        batch, model = self.input_batch, self.vllm_config.model_config
        ids = batch.req_ids
        # The sampler draws for every batch row: a request without sampled rows takes a zero row,
        # made only for it.
        vocabulary = model.get_vocab_size()
        scores = [values.get(req_id) or [torch.zeros(vocabulary)] for req_id in ids]
        logits = torch.stack([row for rows in scores for row in rows])
        if grammar is not None:
            apply_grammar_bitmask(scheduler, grammar, batch, logits)
        # Preserve each seeded request's random stream when the sampler draws for idle rows.
        saved = {i: generator.get_state() for i, generator in batch.generators.items()}
        for i, state in saved.items():
            if ids[i] in values:
                position = len(self.requests[ids[i]].output_token_ids)
                self.draws.setdefault(ids[i], {})[position] = state
        match self.selection:
            case Sampling() as sampling:
                replay = Replay.of(
                    [self.requests[req_id] for req_id in ids],
                    {row for row, req_id in enumerate(ids) if req_id in values},
                    model.return_sampling_mask,
                )
                drawn, logprobs, masks = sampling.sample(logits, batch, replay)
            case Speculation() as speculation:
                # vLLM serves neither trace replay nor sampling masks with speculative decoding.
                drawn, logprobs = speculation.sample(logits, [len(rows) for rows in scores], batch)
                masks = None
            case _:
                assert_never(self.selection)
        for i, state in saved.items():
            if ids[i] not in values:
                _ = batch.generators[i].set_state(state)
        kept = {req_id: row for req_id, row in zip(ids, drawn, strict=True) if req_id in values}
        return kept, logprobs, masks

    def scores_prompt(self, request: CachedRequestState) -> bool:
        """Whether `request` asks for scores of its prompt rows: prompt logprobs, or the logprobs
        of fixed token IDs."""
        return (
            request.in_progress_prompt_logprobs_cpu is not None
            or request.req_id in self.prompt_scores
        )

    def record(self, request: CachedRequestState, position: int, scores: torch.Tensor) -> None:
        """Store the scores `request` asks for of prompt row `position` from that row's vocabulary
        `scores`, `[1, vocab]`, in logits or logprobs as vLLM's logprobs mode reports them."""
        mode = self.vllm_config.model_config.logprobs_mode
        # Prompt rows skip the sampler's processing, so a processed mode reports a raw one's scores.
        match mode:
            case "raw_logits" | "processed_logits":
                values = scores.float()
            case "raw_logprobs" | "processed_logprobs":
                values = Sampler.compute_logprobs(scores)
            case _:
                assert_never(mode)
        if (prompt := request.in_progress_prompt_logprobs_cpu) is not None:
            target = torch.tensor([request.get_token_id(position + 1)], dtype=torch.long)
            part = Sampler.gather_logprobs(values, prompt.logprobs.shape[1] - 1, target)
            for kept, row in (
                (prompt.logprob_token_ids, part.logprob_token_ids),
                (prompt.logprobs, part.logprobs),
                (prompt.selected_token_ranks, part.selected_token_ranks),
            ):
                _ = kept[position : position + 1].copy_(row)
        if (asked := self.prompt_scores.get(request.req_id)) is not None:
            asked.record(position, values[0])


@final
class Pooling(Runner):
    """Pool a decoder's hidden rows, or its label scores as vLLM converts a sequence classifier: one
    score head for sequences and tokens."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__(vllm_config)
        config = vllm_config.model_config
        if config.pooler_config is None:
            raise ValueError("a pooling model requires a pooler configuration")
        self.classifies: bool = config.convert_type == "classify" or config.get_pooling_task(
            TASKS
        ) in ("classify", "token_classify")
        settings = config.hf_text_config.to_dict()
        # The engine converts these tokens' vocabulary rows to a score head, but this adapter does
        # not route vLLM's vocabulary-classifier contract to it.
        if settings.get("method") is not None or (
            self.classifies and settings.get("classifier_from_token")
        ):
            raise NotImplementedError(
                "the Furiosa vLLM adapter does not expose classifier_from_token scores"
            )
        if self.classifies and config.head_dtype != torch.float32:
            raise ValueError(f"a score head computes in float32, not {config.head_dtype}")
        with set_current_vllm_config(vllm_config):
            pooler = DispatchPooler.for_seq_cls if self.classifies else DispatchPooler.for_embedding
            self.pooler: Pooler = pooler(config.pooler_config)

    @override
    def check(self, decoder: Decoder) -> None:
        scores = isinstance(decoder.model, engine.Classifier)
        if self.classifies and not scores:
            architectures = self.vllm_config.model_config.architectures
            raise ValueError(f"{architectures} has no score head to classify with")
        if scores and not self.classifies:
            raise ValueError("a sequence score head requires vLLM classification conversion")
        if isinstance(decoder.model, engine.CausalLM):
            raise NotImplementedError(
                "vLLM pools hidden rows, which the calls of a causal model do not return"
            )

    @override
    def forward(self, scheduler: SchedulerOutput) -> ModelRunnerOutput:
        step, decoder = Step(self, scheduler), self.decoder
        # The columns of a call's rows: a classifier's labels, or every hidden value.
        width = (
            decoder.model.spec.num_labels if isinstance(decoder.model, engine.Classifier) else None
        )
        features: dict[str, list[torch.Tensor]] = {req_id: [] for req_id in step.requests}
        for rows in step.calls():
            output = step.run(rows, [True] * len(rows.ids))
            values = torch.as_tensor(output.to_host(decoder.device).numpy())[:, :width]
            for req_id, row in zip(rows.ids, values, strict=True):
                features[req_id].append(row)
        batch = self.input_batch
        ids, metadata = list(batch.req_ids), batch.get_pooling_metadata()
        lengths = torch.tensor([self.requests[req_id].num_computed_tokens for req_id in ids])
        metadata.build_pooling_cursor(
            np.array([step.scheduled[req_id] for req_id in ids], dtype=np.int32),
            lengths,
            device=torch.device("cpu"),
        )
        hidden = torch.stack([row for req_id in ids for row in features[req_id]])
        # nn.Module.__call__ erases the pooler's declared forward result type.
        pooled = cast("PoolerOutput", self.pooler(hidden, metadata))
        return ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={req_id: index for index, req_id in enumerate(ids)},
            pooler_output=[
                pooled[index] if lengths[index] == metadata.prompt_lens[index] else None
                for index in range(len(ids))
            ],
        )
