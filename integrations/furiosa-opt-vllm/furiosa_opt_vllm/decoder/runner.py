"""What generating and pooling share: a decoder once `Loaded`, its caches once `Ready`, and the
memory vLLM's sleep mode takes from both.

Level 1 of sleep mode keeps the weights staged; level 2 and `release` drop them, and waking reads
the checkpoint's files. Waking restores one tag after another, each awake once restored, so a retry
after a failure restores only what still sleeps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeAlias, assert_never

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR, get_kv_connector

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder import cache
from furiosa_opt_vllm.decoder.cache.offload import RNGDOffloadingConnector
from furiosa_opt_vllm.decoder.inputs import State, Step
from furiosa_opt_vllm.decoder.lora import Adapters
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.sampling import Sampling
from furiosa_opt_vllm.decoder.speculative import Draft, Method, Speculation, speculative
from furiosa_opt_vllm.decoder.speculative.drafter import Drafter

if TYPE_CHECKING:
    from collections.abc import Collection

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.worker.gpu.kv_connector import KVConnector


# The device memory vLLM's sleep mode releases, by the tag vLLM names it with.
Tag: TypeAlias = Literal["weights", "kv_cache"]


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
            # The platform admits only the offloading connector, for a decoder whose layers share
            # one cache.
            assert isinstance(connector, RNGDOffloadingConnector)
            (offloaded,) = caches
            connector.register(offloaded, loaded.decoder.device)
            # vLLM's attention layers, which the engine replaces, hold no cache tensors to register.
            driver = get_kv_connector(self.vllm_config, {})
        self.stage = Ready(loaded, state, config.num_blocks, caches, driver)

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
        output = self.forward(Step(loaded.decoder, ready.caches, adapters, state, scheduler))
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
