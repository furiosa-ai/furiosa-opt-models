"""What generating and pooling runners share: a loaded decoder, its caches, and the memory vLLM's
sleep mode takes from both.

Level 1 keeps the weights staged in host memory and wakes to them; level 2 and `release` drop them,
and waking reads the checkpoint's files. Waking restores one tag after another, each awake once
restored, so a retry after a failure restores only what still sleeps.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, assert_never

from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR, get_kv_connector

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder import cache
from furiosa_opt_vllm.decoder.drafter import Drafter
from furiosa_opt_vllm.decoder.lora import Adapters
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.offload import RNGDOffloadingConnector
from furiosa_opt_vllm.decoder.sampling import Sampling
from furiosa_opt_vllm.decoder.speculative import Draft, Method, Speculation, speculative
from furiosa_opt_vllm.decoder.state import State
from furiosa_opt_vllm.decoder.step import Step

if TYPE_CHECKING:
    from collections.abc import Collection

    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker.gpu.kv_connector import KVConnector

    from furiosa_opt_vllm.decoder.model import Tag


class Runner:
    """A decoder, its caches and the state of the requests vLLM schedules on it."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config: VllmConfig = vllm_config
        # What `load_model` loads: a draft model with the selection, LoRA adapters if enabled.
        self.model: Decoder | None = None
        self.selection: Sampling | Speculation | None = None
        self.adapters: Adapters | None = None
        # What `initialize_kv_cache` allocates: one cache for each spec of the decoder, whose
        # blocks a request's block tables name in order; sleep mode drops the caches alone.
        self.state: State | None = None
        self.blocks: int = 0
        self.caches: list[engine.decoder.Cache] = []
        # vLLM's driver of the KV connector around each step, which does nothing without one.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR
        # The memory sleep mode released.
        self.asleep: set[Tag] = set()

    @property
    def decoder(self) -> Decoder:
        if self.model is None:
            raise RuntimeError("load_model must precede every use of the model")
        return self.model

    @property
    def drafter(self) -> Drafter | None:
        """The draft model loaded beside the target, if the speculative method uses one."""
        return self.selection.drafter if isinstance(self.selection, Speculation) else None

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
        if config.lora_config is not None:
            positions = config.model_config.max_model_len
            self.adapters = Adapters(config.lora_config, decoder.model, decoder.device, positions)
        self.model = decoder
        match speculative(config):
            case None:
                self.selection = Sampling.parse(config)
            case Method.NGRAM:
                self.selection = Speculation.over(NgramProposer(config), config)
            case Method.SUFFIX:
                self.selection = Speculation.over(SuffixDecodingProposer(config), config)
            case Draft() as draft:
                drafter = Drafter.load(draft, decoder, config.model_config)
                self.selection = Speculation.over(drafter, config)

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
        blocks, size = cache.fit(caches, memory), cache.block_bytes(caches)
        if self.drafter is not None:
            blocks = self.drafter.capacity(blocks, size)
        return blocks * size

    def initialize_kv_cache(self, config: KVCacheConfig) -> None:
        state = State.allocate(self.vllm_config, config)
        self.caches = cache.allocate(self.vllm_config, self.decoder, config)
        self.state, self.blocks = state, config.num_blocks
        if self.drafter is not None:
            self.drafter.allocate(self.blocks, state.requests)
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
        decoder, state = self.decoder, self.state
        if state is None:
            raise RuntimeError("initialize_kv_cache must precede execution")
        retired = state.update(scheduler)
        if self.drafter is not None:
            for req_id in retired:
                self.drafter.retire(req_id)
        if not (scheduled := scheduler.num_scheduled_tokens):
            return self.kv_connector.no_forward(scheduler)
        self.kv_connector.pre_forward(scheduler)
        requests = [state.requests[req_id] for req_id in scheduled]
        adapters = {} if self.adapters is None else self.adapters.activate(requests)
        output = self.forward(Step(decoder, self.caches, adapters, state, scheduler))
        self.kv_connector.finish_forward()
        if output is None:
            # Sampling reports the step's transfers with its tokens.
            return None
        transferred = self.kv_connector.post_forward(scheduler.finished_req_ids)
        return output if transferred is None else replace(output, kv_connector_output=transferred)

    def forward(self, step: Step) -> ModelRunnerOutput | None:
        """Run the rows of `step`, and return its output unless `sample_tokens` does."""
        raise NotImplementedError

    def sample_tokens(
        self, grammar: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        raise RuntimeError("a pooling step samples nothing")

    def synchronize(self) -> None:
        """Wait for the calls of the target and its draft model to end."""
        self.decoder.device.synchronize()
        if self.drafter is not None:
            self.drafter.decoder.device.synchronize()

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
        # The cache first, so that one never allocated is refused before the weights leave.
        order: tuple[Tag, ...] = ("kv_cache", "weights")
        for tag in order:
            if tag not in tags or tag in self.asleep:
                continue
            match tag:
                case "kv_cache":
                    if not self.caches:
                        raise RuntimeError("initialize_kv_cache must precede sleep mode")
                    self.caches = []
                case "weights":
                    self.model = self.decoder.release(keep=keep)
                case _:
                    assert_never(tag)
            if self.drafter is not None:
                self.drafter.release(tag, keep=keep)
            self.asleep.add(tag)

    def wake_up(self, tags: Collection[str] | None) -> None:
        """Restore the memory of the sleeping `tags`, or of every sleeping tag."""
        order: tuple[Tag, ...] = ("weights", "kv_cache")
        for tag in order:
            if tag not in self.asleep or (tags is not None and tag not in tags):
                continue
            match tag:
                case "weights":
                    woken = self.decoder.wake()
                    if self.drafter is not None:
                        self.drafter.wake()
                    self.model = woken
                case "kv_cache":
                    device, specs = self.decoder.device, self.decoder.model.spec.cache
                    caches = [engine.decoder.Cache(spec, device, self.blocks) for spec in specs]
                    assert self.state is not None, "only an allocated cache sleeps"
                    if self.drafter is not None:
                        self.drafter.allocate(self.blocks, self.state.requests)
                    self.caches = caches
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
        staged = self.vllm_config.model_config.enable_sleep_mode
        source = self.decoder.reopen()
        draft = None if self.drafter is None else self.drafter.decoder.reopen()
        # The load takes the served weights' memory: their calls end (vLLM does not pause its steps
        # for reload_weights), then their last reference drops.
        self.synchronize()
        self.model = released = self.decoder.release(keep=True)
        loaded = released.load_weights(source, staged=staged)
        if self.drafter is not None and draft is not None:
            try:
                self.drafter.reload(draft, staged=staged)
            except BaseException:
                # The target's new weights leave with the draft's.
                del loaded
                raise
        self.model = loaded
