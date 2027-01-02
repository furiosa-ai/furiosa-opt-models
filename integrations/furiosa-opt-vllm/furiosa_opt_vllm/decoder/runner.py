"""The decoder a server runs, and the runners that generate or pool with it.

- `Decoder` is an engine root and where its weights lie: `Stored` in the checkpoint's files,
  `Staged` in host memory, from which level 1 of sleep mode wakes, or `Active` on the device.
- `Runner` is what generating and pooling share: a decoder once `Loaded`, its caches once `Ready`,
  and the memory vLLM's sleep mode takes from both. Level 1 keeps the weights staged; level 2 and
  `release` drop them, and waking reads the checkpoint's files. Waking restores one tag after
  another, each awake once restored, so a retry after a failure restores only what still sleeps.
- `Causal` generates with the decoder's greedy tokens, or with vLLM's sampler on the host. A greedy
  step's tokens stay on the device until vLLM asks for its output, which it does after it issues the
  next step: that step takes each token from the device as its input, so the device runs the two
  calls back to back. A speculative step reads its greedy tokens at once, since accepting its drafts
  and proposing the next ones take them on the host.
- `Pooling` pools hidden rows, or label scores as vLLM converts a sequence classifier: one score
  head for sequences and tokens.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NoReturn,
    TypeAlias,
    assert_never,
    cast,
    final,
)

import numpy as np
import torch
from typing_extensions import override
from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.platforms import current_platform
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.sample.logits_processor import BUILTIN_LOGITS_PROCESSORS
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
from vllm.v1.structured_output.utils import apply_grammar_bitmask
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR, get_kv_connector

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, checkpoint
from furiosa_opt_vllm.decoder import cache
from furiosa_opt_vllm.decoder.cache.offload import RNGDOffloadingConnector
from furiosa_opt_vllm.decoder.config import greedy, options, root
from furiosa_opt_vllm.decoder.inputs import State, Step, Token, read, resends
from furiosa_opt_vllm.decoder.lora import Adapters
from furiosa_opt_vllm.decoder.sampling import Sampling
from furiosa_opt_vllm.decoder.speculative import Draft, Method, Speculation, speculative
from furiosa_opt_vllm.decoder.speculative.drafter import Drafter
from furiosa_opt_vllm.disaggregation.transfer import (
    MOONCAKE_CONNECTORS,
    NIXL_CONNECTORS,
)
from furiosa_opt_vllm.disaggregation.transfer import (
    has_connector as configured_connector,
)

if TYPE_CHECKING:
    from collections.abc import Collection

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.pooler.abstract import Pooler
    from vllm.tasks import PoolingTask
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.outputs import (
        KVConnectorOutput,
        LogprobsLists,
        PoolerOutput,
        SamplingMaskLists,
    )
    from vllm.v1.worker.gpu.kv_connector import KVConnector

    from furiosa_opt_vllm.checkpoint import Location
    from furiosa_opt_vllm.decoder.config import Options, Root

# The device memory vLLM's sleep mode releases, by the tag vLLM names it with.
Tag: TypeAlias = Literal["weights", "kv_cache"]

TASKS: Final[tuple[PoolingTask, ...]] = ("embed", "classify", "token_embed", "token_classify")


def _connector_leaves(connector: Any) -> tuple[Any, ...]:
    """Flatten vLLM's optional MultiConnector to the worker connectors it drives."""
    if isinstance(connector, MultiConnector):
        return tuple(
            leaf for child in connector.sub_connectors for leaf in _connector_leaves(child)
        )
    return (connector,)


def _cache_transfer_hooks() -> tuple[tuple[Any, Any], ...]:
    if not has_kv_transfer_group():
        return ()
    hooks = []
    for connector in _connector_leaves(get_kv_transfer_group()):
        release = getattr(connector, "_release_furiosa_engine_caches", None)
        restore = getattr(connector, "_restore_furiosa_engine_caches", None)
        if release is None and restore is None:
            continue
        if not callable(release) or not callable(restore):
            raise TypeError(
                "KV-transfer adapters must implement cache release and restore together"
            )
        hooks.append((release, restore))
    return tuple(hooks)


def _release_cache_transfer_views(caches: tuple[engine.decoder.Cache, ...]) -> None:
    released = []
    try:
        for release, restore in _cache_transfer_hooks():
            release(caches)
            released.append(restore)
    except BaseException as release_error:
        restore_errors = []
        for restore in reversed(released):
            try:
                restore(caches)
            except BaseException as error:
                restore_errors.append(error)
        if restore_errors:
            raise BaseExceptionGroup(
                "KV-transfer cache release and rollback failed", [release_error, *restore_errors]
            ) from None
        raise


def _restore_cache_transfer_views(caches: tuple[engine.decoder.Cache, ...]) -> None:
    released = []
    try:
        for release, restore in _cache_transfer_hooks():
            restore(caches)
            released.append(release)
    except BaseException as restore_error:
        release_errors = []
        for release in reversed(released):
            try:
                release(caches)
            except BaseException as error:
                release_errors.append(error)
        if release_errors:
            raise BaseExceptionGroup(
                "KV-transfer cache restore and rollback failed", [restore_error, *release_errors]
            ) from None
        raise


@dataclass(frozen=True, slots=True)
class Stored:
    """The weights lie in the checkpoint's files alone."""


@dataclass(frozen=True, slots=True)
class Staged:
    """The weights last loaded lie in host memory, whatever later happens to the files."""

    model: Root[engine.host.Dram]


@dataclass(frozen=True, slots=True)
class Active:
    """The weights lie on the device, and where else they lie while it holds them."""

    model: Root[engine.device.Dram]
    beneath: Stored | Staged


@dataclass(frozen=True, slots=True)
class Decoder:
    """An engine root on its checkpoint's files, where its weights lie, the options and checkpoint
    it opens from, the device it runs on and the vocabulary its token IDs index."""

    model: Root[engine.host.Storage]
    weights: Stored | Staged | Active
    # Whether a load keeps the weights in host memory too, as sleep mode wakes from there.
    stages: bool
    options: Options
    checkpoint: Location
    device: engine.Device
    vocabulary: int

    @classmethod
    def load(cls, config: VllmConfig) -> Decoder:
        """The checkpoint of `config` on the chips vLLM assigns its local ranks, every PE of each,
        with the options the platform checked at startup. Refuses a resolved `max_model_len` past
        the decoder's window."""
        settings = config.model_config
        loads = options(config)
        location = checkpoint.locate(settings, config.load_config.download_dir)
        model = root(location.open(), loads)
        window = model.spec.window
        if settings.max_model_len > window:
            raise Refused("max_model_len", f"requires max_model_len at most {window}")
        ranks = range(config.parallel_config.tensor_parallel_size)
        chips = [current_platform.device_id_to_physical_device_id(rank) for rank in ranks]
        return cls(
            model,
            Stored(),
            settings.enable_sleep_mode,
            loads,
            location,
            engine.Device(engine.Placement(chips, range(engine.Placement.PE_COUNT))),
            settings.get_vocab_size(),
        ).reload(model)

    @property
    def active(self) -> Root[engine.device.Dram]:
        """The root on the device, which runs calls."""
        if not isinstance(self.weights, Active):
            raise RuntimeError(
                "no weights are on the device: wake them up, or reload them after a failed reload"
            )
        return self.weights.model

    def sleep(self, *, keep: bool) -> Decoder:
        """This decoder without weights on the device, and with its staged ones only if `keep`."""
        beneath = self.weights.beneath if isinstance(self.weights, Active) else self.weights
        return replace(self, weights=beneath if keep else Stored())

    def wake(self) -> Decoder:
        """This decoder awake with its staged weights, or its files' when it keeps none."""
        match self.weights:
            case Active():
                return self
            case Staged(model) as staged:
                return replace(self, weights=Active(model.to_device(self.device), staged))
            case Stored():
                return self.reload(self.reopen())

    def reopen(self) -> Root[engine.host.Storage]:
        """This decoder's root on its checkpoint's files as they are now."""
        return type(self.model)(self.checkpoint.open(), **self.options)

    def reload(self, source: Root[engine.host.Storage]) -> Decoder:
        """This decoder awake with the weights of `source`. The device must have room for them, so
        a served decoder sleeps first."""
        if not self.stages:
            return replace(self, weights=Active(source.to_device(self.device), Stored()))
        host = source.to_host()
        return replace(self, weights=Active(host.to_device(self.device), Staged(host)))


@dataclass(frozen=True, slots=True)
class Init:
    """A runner before `load_model`."""


@dataclass(slots=True)
class Loaded:
    """A runner once `load_model` loaded its decoder, what selects its tokens, with a draft model if
    one proposes them, and its LoRA adapters if enabled."""

    decoder: Decoder
    selection: Sampling | Speculation
    adapters: Adapters | None

    @property
    def drafter(self) -> Drafter | None:
        """The draft model loaded beside the target, if the speculative method uses one."""
        return self.selection.drafter if isinstance(self.selection, Speculation) else None


@dataclass(slots=True)
class Ready:
    """A loaded runner once `initialize_kv_cache` allocated its caches."""

    loaded: Loaded
    state: State
    # The blocks of each cache, which waking allocates again.
    blocks: int
    # One cache for each spec of the decoder, whose blocks a request's block tables name in order;
    # none while they sleep.
    caches: list[engine.decoder.Cache]
    # vLLM's driver of the KV connector around each step, which does nothing without one.
    connector: KVConnector
    cache_groups: tuple[int, ...] = ()


class Runner(ABC):
    """A decoder, its caches and the state of the requests vLLM schedules on it."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config: VllmConfig = vllm_config
        self.stage: Init | Loaded | Ready = Init()
        # The memory sleep mode released.
        self.asleep: set[Tag] = set()

    @property
    def loaded(self) -> Loaded:
        match self.stage:
            case Init():
                raise RuntimeError("load_model must precede every use of the model")
            case Loaded() as loaded:
                return loaded
            case Ready(loaded=loaded):
                return loaded

    @property
    def ready(self) -> Ready:
        if not isinstance(self.stage, Ready):
            raise RuntimeError("initialize_kv_cache must precede every use of the cache")
        return self.stage

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        """Load the decoder vLLM's model config names, and a draft model beside it."""
        if load_dummy_weights:
            raise ValueError("the engine loads only checkpoint weights")
        config = self.vllm_config
        decoder = Decoder.load(config)
        self.check(decoder)
        for spec in decoder.model.spec.cache:
            if (
                isinstance(spec, engine.decoder.cache.Spec.Paged)
                and spec.block_size != config.cache_config.block_size
            ):
                raise ValueError(f"the compiled cache uses block_size={spec.block_size}")
        adapters = None
        if config.lora_config is not None:
            positions = config.model_config.max_model_len
            adapters = Adapters(config.lora_config, decoder.model, decoder.device, positions)
        match speculative(config):
            case None:
                selection = Sampling.parse(config)
            case Method.NGRAM:
                selection = Speculation.over(NgramProposer(config), config)
            case Method.SUFFIX:
                selection = Speculation.over(SuffixDecodingProposer(config), config)
            case Draft() as draft:
                drafter = Drafter.load(draft, decoder, config.model_config)
                selection = Speculation.over(drafter, config)
        self.stage = Loaded(decoder, selection, adapters)

    @abstractmethod
    def check(self, decoder: Decoder) -> None:
        """Refuse a `decoder` whose calls do not return what this runner reads."""

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return cache.describe(self.vllm_config, self.loaded.decoder)

    def available_memory(self) -> int:
        loaded, config = self.loaded, self.vllm_config.cache_config
        device = loaded.decoder.device
        # A call allocates its buffers as it runs, from the memory the caches leave free.
        memory = config.kv_cache_memory_bytes
        if memory is None:
            memory = cache.budget(device, config.gpu_memory_utilization)
        elif memory > device.available:
            raise ValueError("requested KV memory exceeds available memory")
        caches = loaded.decoder.model.spec.cache
        blocks, size = cache.fit(caches, memory), cache.block_bytes(caches)
        if loaded.drafter is not None:
            blocks = loaded.drafter.capacity(blocks, size)
        return blocks * size

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        loaded, state = self.loaded, State.allocate(self.vllm_config, config)
        caches = cache.allocate(self.vllm_config, loaded.decoder, config)
        if loaded.drafter is not None:
            loaded.drafter.allocate(config.num_blocks, state.requests)
        driver: KVConnector = NO_OP_KV_CONNECTOR
        if has_kv_transfer_group():
            connector = get_kv_transfer_group()
            leaves = _connector_leaves(connector)
            for leaf in leaves:
                if isinstance(leaf, RNGDOffloadingConnector):
                    leaf.register(caches, loaded.decoder.device)
            if configured_connector(self.vllm_config.kv_transfer_config, MOONCAKE_CONNECTORS):
                from furiosa_opt_vllm.disaggregation.mooncake import FuriosaMooncakeConnector

                for leaf in leaves:
                    if isinstance(leaf, FuriosaMooncakeConnector):
                        leaf.register_engine_cache(self, tuple(caches), config)
            if configured_connector(self.vllm_config.kv_transfer_config, NIXL_CONNECTORS):
                from furiosa_opt_vllm.disaggregation.nixl import cache_views

                # NIXL registers a host page pool because the engine's HBM cache has no torch
                # tensor view for vLLM to register.
                kv_caches = cache_views(self, tuple(caches), config)
            else:
                # Mooncake registers its host pool above; native offloading registers the engine
                # cache above. Neither exposes framework attention tensors.
                kv_caches = {}
            driver = get_kv_connector(self.vllm_config, kv_caches)
        indices = cache.group_indices(loaded.decoder.model.spec.cache, config.kv_cache_groups)
        self.stage = Ready(
            loaded,
            state,
            config.num_blocks,
            caches,
            driver,
            tuple(indices[index] for index in range(len(caches))),
        )

    def execute_model(self, scheduler: SchedulerOutput) -> ModelRunnerOutput | None:
        ready = self.ready
        loaded, state, connector = ready.loaded, ready.state, ready.connector
        retired = state.update(scheduler)
        if loaded.drafter is not None:
            for req_id in retired:
                loaded.drafter.retire(req_id)
        if not (scheduled := scheduler.num_scheduled_tokens):
            return connector.no_forward(scheduler)
        connector.pre_forward(scheduler)
        requests = [state.requests[req_id] for req_id in scheduled]
        adapters = {} if loaded.adapters is None else loaded.adapters.activate(requests)
        output = self.forward(
            Step(loaded.decoder, ready.caches, adapters, state, scheduler, ready.cache_groups)
        )
        connector.finish_forward()
        if output is None:
            # Sampling reports the step's transfers with its tokens.
            return None
        transferred = connector.post_forward(scheduler.finished_req_ids)
        return output if transferred is None else replace(output, kv_connector_output=transferred)

    @abstractmethod
    def forward(self, step: Step) -> ModelRunnerOutput | None:
        """Run the rows of `step`, and return its output unless `sample_tokens` does."""

    def synchronize(self) -> None:
        """Wait for the calls of the target and its draft model to end."""
        loaded = self.loaded
        loaded.decoder.device.synchronize()
        if loaded.drafter is not None:
            loaded.drafter.decoder.device.synchronize()

    def sleep(self, level: int) -> None:
        """Release the weights and the KV cache; level 1 keeps the weights in host memory."""
        self.release(("weights", "kv_cache"), keep=level == 1)

    def release(self, tags: Collection[str], *, keep: bool = False) -> None:
        """Release the device memory of the awake `tags`, a draft model's along with the target's;
        `keep` leaves the weights staged in host memory."""
        if not self.vllm_config.model_config.enable_sleep_mode:
            raise Refused(
                "enable_sleep_mode",
                "sleeps only with enable_sleep_mode, which keeps the weights in host memory for "
                + "level 1",
            )
        self.synchronize()
        loaded = self.loaded
        # The cache first, so that one never allocated is refused before the weights leave.
        order: tuple[Tag, ...] = ("kv_cache", "weights")
        for tag in order:
            if tag not in tags or tag in self.asleep:
                continue
            match tag:
                case "kv_cache":
                    caches = tuple(self.ready.caches)
                    _release_cache_transfer_views(caches)
                    self.ready.caches = []
                case "weights":
                    loaded.decoder = loaded.decoder.sleep(keep=keep)
                case _:
                    assert_never(tag)
            if loaded.drafter is not None:
                loaded.drafter.release(tag, keep=keep)
            self.asleep.add(tag)

    def wake_up(self, tags: Collection[str] | None) -> None:
        """Restore the memory of the sleeping `tags`, or of every sleeping tag."""
        loaded = self.loaded
        order: tuple[Tag, ...] = ("weights", "kv_cache")
        for tag in order:
            if tag not in self.asleep or (tags is not None and tag not in tags):
                continue
            match tag:
                case "weights":
                    woken = loaded.decoder.wake()
                    if loaded.drafter is not None:
                        loaded.drafter.wake()
                    loaded.decoder = woken
                case "kv_cache":
                    ready = self.ready
                    device, specs = loaded.decoder.device, loaded.decoder.model.spec.cache
                    caches = [engine.decoder.Cache(spec, device, ready.blocks) for spec in specs]
                    if loaded.drafter is not None:
                        loaded.drafter.allocate(ready.blocks, ready.state.requests)
                    _restore_cache_transfer_views(tuple(caches))
                    ready.caches = caches
                case _:
                    assert_never(tag)
            self.asleep.remove(tag)
        self.synchronize()

    def reload(self) -> None:
        """Load the awake weights, a draft model's with the target's, again from the checkpoints'
        files, into the device memory the served ones free first.

        Files that cannot be opened keep the served weights. A failed load leaves the target none on
        the device, and each decoder the ones it staged before."""
        if "weights" in self.asleep:
            raise RuntimeError("reload_weights requires awake weights; wake them up first")
        loaded = self.loaded
        source = loaded.decoder.reopen()
        draft = None if loaded.drafter is None else loaded.drafter.decoder.reopen()
        # The load takes the served weights' memory: their calls end (vLLM does not pause its steps
        # for reload_weights), then their last reference drops.
        self.synchronize()
        loaded.decoder = loaded.decoder.sleep(keep=True)
        woken = loaded.decoder.reload(source)
        if loaded.drafter is not None and draft is not None:
            try:
                loaded.drafter.reload(draft)
            except BaseException:
                # The target's new weights leave with the draft's.
                del woken
                raise
        loaded.decoder = woken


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

    def sample_tokens(
        self, grammar: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if self.pending is None:
            raise RuntimeError("execute_model must precede sampling")
        (step, outputs), self.pending = self.pending, None
        state, scheduler, device = step.state, step.scheduler, step.decoder.device
        # As vLLM's runners do, the connector finishes the step's transfers once it is sampled.
        ready = self.ready
        selection = ready.loaded.selection
        transferred = ready.connector.post_forward(scheduler.finished_req_ids)
        ids = list(state.batch.req_ids)
        logprobs = masks = None
        match outputs, selection:
            case Argmax(values=values), Speculation():
                drawn = selection.accept(values, state.batch, device)
            case Argmax(values=values), _:
                # A request's one sampled row selects its next token, which the next call may take
                # on the device.
                tokens = {req_id: row for req_id, (row,) in values.items()}
                state.selecting.update(tokens)
                collected = Collected(state, device, ids, tokens, transferred)
                self.issued.append(collected)
                return collected
            case Logits(values=values), _:
                drawn, logprobs, masks = draw(selection, state, values, scheduler, grammar)
        sampled = {req_id: drawn.get(req_id, []) for req_id in ids}
        output = state.report(sampled, logprobs, masks)
        output.kv_connector_output = transferred
        if isinstance(selection, Speculation):
            selection.propose(
                state.batch, list(sampled.values()), scheduler.num_spec_tokens_to_schedule
            )
        return output


def draw(
    selection: Sampling | Speculation,
    state: State,
    values: Mapping[str, list[torch.Tensor]],
    scheduler: SchedulerOutput,
    grammar: GrammarOutput | None,
) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
    """The tokens `selection` draws from the scores `values` of each request's sampled rows under
    the step's grammar, the logprobs of every batch row, and its supports when vLLM asks for
    sampling masks."""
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
    match selection:
        case Sampling():
            drawn, logprobs, masks = selection.sample(logits, state, sampled)
        case Speculation():
            # vLLM serves neither trace replay nor sampling masks with speculative decoding.
            drawn, logprobs = selection.sample(logits, [len(rows) for rows in scores], batch)
        case _:
            assert_never(selection)
    # An idle row's draw does not advance its request's random stream.
    for row in streams.keys() - sampled:
        _ = batch.generators[row].set_state(streams[row])
    return {ids[row]: drawn[row] for row in sampled}, logprobs, masks


@final
class Pooling(Runner):
    """Pool the hidden rows or label scores a decoder's calls return."""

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
        scores = decoder.model.spec.num_labels is not None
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
    def forward(self, step: Step) -> ModelRunnerOutput:
        decoder, batch, scheduled = step.decoder, step.state.batch, step.scheduler
        # The columns of a call's rows: a classifier's labels, or every hidden value.
        width = decoder.model.spec.num_labels
        features: dict[str, list[torch.Tensor]] = {}
        for rows in step.calls():
            output = step.run(rows, [True] * len(rows.ids))
            values = torch.as_tensor(output.to_host(decoder.device).numpy())[:, :width]
            for req_id, row in zip(rows.ids, values, strict=True):
                features.setdefault(req_id, []).append(row)
        ids, metadata = list(batch.req_ids), batch.get_pooling_metadata()
        lengths = torch.tensor([step.state.requests[req_id].num_computed_tokens for req_id in ids])
        metadata.build_pooling_cursor(
            np.array([scheduled.num_scheduled_tokens[req_id] for req_id in ids], dtype=np.int32),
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

    def sample_tokens(self, _grammar: GrammarOutput | None) -> NoReturn:
        raise RuntimeError("a pooling step samples nothing")
