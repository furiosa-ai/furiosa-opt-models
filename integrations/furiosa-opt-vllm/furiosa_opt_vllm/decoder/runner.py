# pyright: reportImportCycles=false
"""What generating and pooling share: a decoder once `Loaded`, its caches once `Ready`, and the
memory vLLM's sleep mode takes from both.

Level 1 of sleep mode keeps the weights staged; level 2 and `release` drop them, and waking reads
the checkpoint's files. Waking restores one tag after another, each awake once restored, so a retry
after a failure restores only what still sleeps.
"""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, NoReturn, TypeAlias, assert_never

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.cpu.kv_connector import NO_OP_KV_CONNECTOR, get_kv_connector

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.config import Section
from furiosa_opt_vllm.decoder import cache
from furiosa_opt_vllm.decoder.cache.manager import Classes, publish
from furiosa_opt_vllm.decoder.cache.offload import RNGDOffloadingConnector
from furiosa_opt_vllm.decoder.inputs import State, Step
from furiosa_opt_vllm.decoder.lora import Adapters
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.sampling import Sampling
from furiosa_opt_vllm.decoder.speculative import Draft, Method, Speculation, speculative
from furiosa_opt_vllm.decoder.speculative.drafter import (
    Drafter,
    NgramProposer,
    SuffixDecodingProposer,
)

if TYPE_CHECKING:
    from collections.abc import Collection

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
    from vllm.v1.worker.cpu.kv_connector import KVConnector

# The device memory vLLM's sleep mode releases, by the tag vLLM names it with.
Tag: TypeAlias = Literal["weights", "kv_cache"]


class Runner(ABC):
    """A decoder, its caches and the state of the requests vLLM schedules on it."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config: VllmConfig = vllm_config
        self.stage: Loaded | Ready | None = None
        # The memory sleep mode released.
        self.asleep: set[Tag] = set()
        # The collections a step runs once its calls are submitted, in place of Python's own.
        self.collect: Literal["young"] | int | None = Section.parse(vllm_config).collect
        self.steps: int = 0
        if self.collect is not None:
            gc.disable()

    @property
    def loaded(self) -> Loaded:
        match self.stage:
            case None:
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
                selection = Sampling()
            case Method.NGRAM:
                selection = Speculation(NgramProposer(config))
            case Method.SUFFIX:
                selection = Speculation(SuffixDecodingProposer(config))
            case Draft() as draft:
                selection = Speculation(Drafter.load(draft, decoder, config.model_config))
        self.stage = Loaded(decoder, selection, adapters)

    @abstractmethod
    def check(self, decoder: Decoder) -> None:
        """Refuse a `decoder` whose calls do not return what this runner reads."""

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return cache.describe(self.vllm_config, self.loaded.decoder)

    def available_memory(self) -> int:
        loaded, config = self.loaded, self.vllm_config.cache_config
        device, caches = loaded.decoder.device, loaded.decoder.model.spec.cache
        if not caches:
            return 0
        # vLLM divides what it is given by its one page size.
        page = max(
            layer.spec.page_size_bytes for layer in self.get_kv_cache_layer_configs().values()
        )
        for spec in caches:
            if isinstance(spec, engine.decoder.cache.Spec.Partitioned):
                held = spec.blocks * spec.chips * page
                return min(held, config.kv_cache_memory_bytes or held)
        pagers = cache.names(caches, caching=config.enable_prefix_caching)
        paged = [spec for spec, name in zip(caches, pagers, strict=True) if name is not None]
        # The states the runner assigns take their memory first.
        assigned = [spec for spec, name in zip(caches, pagers, strict=True) if name is None]
        reserved = cache.block_bytes(assigned) * self.vllm_config.scheduler_config.max_num_seqs
        # A call allocates its buffers as it runs, from the memory the caches leave free.
        memory = config.kv_cache_memory_bytes
        if memory is None:
            budget = cache.budget(device, config.resolved_gpu_memory_utilization)
            memory = max(0, budget - reserved)
        elif memory > device.available - reserved:
            raise ValueError("requested KV memory exceeds available memory")
        blocks = cache.fit(paged, memory)
        if loaded.drafter is not None:
            blocks = loaded.drafter.capacity(blocks, cache.block_bytes(paged))
        return blocks * page

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        loaded = self.loaded
        caches, layout = cache.allocate(self.vllm_config, loaded.decoder, config)
        # The calls of a causal model select every token, unless rejection or a proposer reads them.
        selects = isinstance(loaded.decoder.model, engine.CausalLM)
        mirrored = not (selects and isinstance(loaded.selection, Sampling))
        state = State.allocate(self.vllm_config, layout, mirrored=mirrored)
        if loaded.drafter is not None:
            loaded.drafter.allocate(config.num_blocks, state.requests)
        self.publish(layout, config)
        driver: KVConnector = NO_OP_KV_CONNECTOR
        offloading = None
        if has_kv_transfer_group():
            offloading = get_kv_transfer_group()
            # The platform admits only the offloading connector, for a decoder the engine holds.
            assert isinstance(offloading, RNGDOffloadingConnector)
            offloading.register(caches, layout, loaded.decoder.device)
            # vLLM's attention layers, which the engine replaces, hold no cache tensors to register.
            driver = get_kv_connector(self.vllm_config, {})
        self.stage = Ready(
            loaded,
            state,
            config.num_blocks,
            caches,
            [held.count for held in caches],
            driver,
            offloading,
        )

    def publish(self, layout: cache.Layout, config: KVCacheConfig) -> None:
        """State what a launch holds of a partitioned cache, in the blocks `config` assigns, for the
        scheduler vLLM builds next."""
        limits, scheduler = self.loaded.decoder.model.spec, self.vllm_config.scheduler_config
        for spec, roles in zip(limits.cache, layout.roles, strict=True):
            if not isinstance(spec, engine.decoder.cache.Spec.Partitioned) or roles is None:
                continue
            classes = None
            if spec.halves:
                run = config.num_blocks // spec.chips
                halved = {
                    group for role, group in zip(spec.roles, roles, strict=True) if role.halves
                }
                classes = Classes(
                    ((1, run - spec.halves), (run - spec.halves, run)),
                    tuple(int(group in halved) for group in range(len(config.kv_cache_groups))),
                    units=(1, 2),
                )
            if scheduler.max_num_scheduled_tokens is None:
                scheduler.max_num_scheduled_tokens = min(
                    scheduler.max_num_batched_tokens, limits.rows
                )
            publish(
                self.vllm_config,
                spec.chips,
                rows=limits.rows,
                pieces=limits.prompt_slots,
                classes=classes,
            )

    def execute_model(self, scheduler: SchedulerOutput) -> ModelRunnerOutput | None:
        ready = self.ready
        loaded, state, connector = ready.loaded, ready.state, ready.connector
        if copies := scheduler.kv_cache_block_copies:
            layout = state.entries.layout
            cache.copy_states(ready.caches, layout, loaded.decoder.device, copies)
        retired = state.update(scheduler)
        if isinstance(loaded.selection, Speculation):
            for req_id in retired:
                loaded.selection.retire(req_id)
        if not (scheduled := scheduler.num_scheduled_tokens):
            idle = connector.no_forward(scheduler)
            self.settle()
            return idle
        connector.pre_forward(scheduler)
        adapters = {}
        if loaded.adapters is not None:
            adapters = loaded.adapters.activate([state.requests[req_id] for req_id in scheduled])
        try:
            output = self.forward(Step(loaded.decoder, ready.caches, adapters, state, scheduler))
        except RuntimeError as exc:
            raise_primary(loaded.decoder.device, exc)
        connector.finish_forward()
        if self.collect is not None:
            self.steps += 1
            older = isinstance(self.collect, int) and self.steps % self.collect == 0
            _ = gc.collect(int(older))
        if output is None:
            # Sampling reports the step's transfers with its tokens.
            return None
        transferred = connector.post_forward(scheduler.finished_req_ids)
        self.settle()
        return output if transferred is None else replace(output, kv_connector_output=transferred)

    def settle(self) -> None:
        """Start the transfers a step leaves for when the device's reads ended."""
        self.ready.flush_stores()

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
                    caches = [
                        engine.decoder.Cache(spec, device, count)
                        for spec, count in zip(specs, ready.counts, strict=True)
                    ]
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
    # The blocks vLLM pages.
    blocks: int
    # One cache for each spec of the decoder; none while they sleep.
    caches: list[engine.decoder.Cache]
    # The entries of each cache, which waking allocates again.
    counts: list[int]
    # vLLM's driver of the KV connector around each step, which does nothing without one.
    connector: KVConnector
    # The connector that offloads the caches' blocks, if one does.
    offloading: RNGDOffloadingConnector | None

    def flush_stores(self) -> None:
        """Start the KV connector's transfers, which contend with the device's reads."""
        if self.offloading is not None:
            self.offloading.flush_stores()


def raise_primary(device: engine.Device, error: RuntimeError) -> NoReturn:
    """Surface a distinct primary failure from `device.synchronize()` ahead of `error`."""
    try:
        device.synchronize()
    except RuntimeError as primary:
        if str(primary) != str(error):
            raise primary from error
    raise error
