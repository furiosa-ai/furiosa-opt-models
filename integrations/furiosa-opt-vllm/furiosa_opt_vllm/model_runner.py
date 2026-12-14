from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, assert_never, final

import torch
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.worker.cpu.kv_connector import get_kv_connector

from furiosa_opt_vllm import embedding, generation, load, multimodal, paging, request
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.generation import sequence
from furiosa_opt_vllm.multimodal import Media
from furiosa_opt_vllm.offload import RNGDOffloadingConnector
from furiosa_opt_vllm.runner import Runner

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig, KVCacheSpec
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput


@final
class FuriosaModelRunner(Runner):
    device: torch.device = torch.device("cpu")

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__(vllm_config)
        embedding.configure(self)

    @property
    def supports_mm_inputs(self) -> bool:
        return isinstance(self.model, Media)

    def get_model(self) -> Media:
        if not isinstance(self.model, Media):
            raise RuntimeError("no media encoder is loaded")
        return self.model

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        load.bind(self, load_dummy_weights=load_dummy_weights)

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return paging.describe(self)

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {name: layer.spec for name, layer in paging.describe(self).items()}

    def available_memory(self) -> int:
        return paging.available(self)

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        paging.initialize(self, kv_cache_config)
        if not has_kv_transfer_group():
            return
        connector = get_kv_transfer_group()
        # The platform admits only the offloading connector, for the cache of a decoder the engine
        # holds.
        assert isinstance(connector, RNGDOffloadingConnector) and self.cache is not None
        assert isinstance(self.model, Decoder) and self.model.model is not None
        connector.register(
            self.cache, self.tables, self.model.device, self.model.model.chips, self.model.model
        )
        # vLLM's attention layers, which the engine replaces, hold no cache tensors to register.
        self.kv_connector = get_kv_connector(self.vllm_config, {})

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput | None:
        if self.model is None:
            raise RuntimeError("load_model must precede execution")
        if self.pending is not None:
            raise RuntimeError("sample_tokens must collect the previous execution")
        request.update(self, scheduler_output)
        if isinstance(self.model, Media):
            return multimodal.step(self.model, scheduler_output, self.requests)
        if not scheduler_output.num_scheduled_tokens:
            idle = self.kv_connector.no_forward(scheduler_output)
            if not self.issued:
                self.flush_stores()
            paging.zero(self, scheduler_output.new_block_ids_to_zero)
            return idle
        # Zero newly allocated shared pages after fenced stores finish and before device calls.
        self.kv_connector.pre_forward(scheduler_output)
        paging.zero(self, scheduler_output.new_block_ids_to_zero)
        match self.model:
            case Decoder():
                output = sequence.forward(self, self.model, scheduler_output)
            case _:
                assert_never(self.model)
        self.kv_connector.finish_forward()
        if output is None:
            # Sampling reports the step's transfers with its tokens.
            return None
        transferred = self.kv_connector.post_forward(scheduler_output.finished_req_ids)
        if not self.issued:
            self.flush_stores()
        return output if transferred is None else replace(output, kv_connector_output=transferred)

    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        return generation.sample(self, grammar_output)
