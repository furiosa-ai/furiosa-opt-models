"""Host-side request and batch state for Model Runner V2 execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, final

import numpy as np
import torch
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray
    from vllm.config import VllmConfig
    from vllm.lora.request import LoRARequest
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor
    from vllm.v1.worker.gpu.states import RequestState


@dataclass(slots=True)
class CachedRequestState:
    """Per-request host state kept across steps while the request is live."""

    req_id: str
    prompt_token_ids: list[int] | None
    mm_features: list[MultiModalFeatureSpec]
    sampling_params: SamplingParams | None
    generator: torch.Generator | None
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int
    output_token_ids: list[int]
    prompt_embeds: torch.Tensor | None = None
    prompt_is_token_ids: list[bool] | None = None
    pooling_params: PoolingParams | None = None
    lora_request: LoRARequest | None = None
    in_progress_prompt_logprobs_cpu: LogprobsTensors | None = None
    prev_num_draft_len: int = 0

    @property
    def num_prompt_tokens(self) -> int:
        if self.prompt_token_ids is not None:
            return len(self.prompt_token_ids)
        if self.prompt_embeds is not None:
            return self.prompt_embeds.shape[0]
        return 0

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + len(self.output_token_ids)

    def get_token_id(self, idx: int) -> int:
        n_prompt = self.num_prompt_tokens
        if idx < n_prompt:
            return self.prompt_token_ids[idx] if self.prompt_token_ids is not None else -1
        offset = idx - n_prompt
        if 0 <= offset < len(self.output_token_ids):
            return self.output_token_ids[offset]
        return -1


@final
class InputBatch:
    """Dense host batch table for active requests, token buffers, and custom logits processors."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        vocab_size: int,
        *,
        vllm_config: VllmConfig | None = None,
        is_pooling_model: bool = False,
    ) -> None:
        self.device: torch.device = torch.device("cpu")
        self.max_num_reqs: int = max_num_reqs
        self.max_model_len: int = max_model_len
        self.vocab_size: int = vocab_size
        self.is_pooling_model: bool = is_pooling_model

        self.req_ids: list[str] = []
        self.req_id_to_index: dict[str, int] = {}
        self.req_output_token_ids: list[list[int] | None] = []
        self._removed: list[int] = []

        self.token_ids_cpu_tensor: torch.Tensor = torch.zeros(
            (max_num_reqs, max_model_len), dtype=torch.int32
        )
        self.token_ids_cpu: NDArray[np.int32] = self.token_ids_cpu_tensor.numpy()
        self.num_tokens_no_spec_cpu_tensor: torch.Tensor = torch.zeros(
            max_num_reqs, dtype=torch.int32
        )
        self.num_tokens_no_spec: NDArray[np.int32] = self.num_tokens_no_spec_cpu_tensor.numpy()
        self.num_prompt_tokens_cpu_tensor: torch.Tensor = torch.zeros(
            max_num_reqs, dtype=torch.int32
        )
        self.num_prompt_tokens: NDArray[np.int32] = self.num_prompt_tokens_cpu_tensor.numpy()
        self.prefill_len: torch.Tensor = torch.zeros(max_num_reqs, dtype=torch.int32)
        self.prefill_len_np: NDArray[np.int32] = self.prefill_len.numpy()
        self.num_computed_tokens_cpu_tensor: torch.Tensor = torch.zeros(
            max_num_reqs, dtype=torch.int32
        )
        self.num_computed_tokens_cpu: NDArray[np.int32] = (
            self.num_computed_tokens_cpu_tensor.numpy()
        )

        # Aliases read by vLLM V2 custom logits processors via LogitsProcRequestState.
        self.all_token_ids: torch.Tensor = self.token_ids_cpu_tensor
        self.prompt_len: torch.Tensor = self.num_prompt_tokens_cpu_tensor
        self.total_len: torch.Tensor = self.num_tokens_no_spec_cpu_tensor

        self.generators: dict[int, torch.Generator] = {}
        self.spec_token_ids: list[list[int]] = [[] for _ in range(max_num_reqs)]
        self.sampling_params: dict[int, SamplingParams] = {}
        self.pooling_params: dict[int, PoolingParams] = {}
        self.pooling_states: dict[int, PoolingStates] = {}

        if vllm_config is not None:
            custom = vllm_config.model_config.logits_processors or ()
            # InputBatch exposes the same host buffers as vLLM's RequestState for V2 processors.
            self.custom_logitsprocs: list[LogitsProcessor] = build_custom_logits_processors(
                vllm_config,
                cast("RequestState", cast("object", self)),
                is_pooling_model,
                custom_logitsprocs=custom,
            )
        else:
            self.custom_logitsprocs = []

    @property
    def num_reqs(self) -> int:
        return len(self.req_id_to_index)

    def add_request(self, request: CachedRequestState) -> int:
        req_id = request.req_id
        if self._removed:
            req_index = self._removed.pop()
            self.req_ids[req_index] = req_id
            self.req_output_token_ids[req_index] = request.output_token_ids
        else:
            req_index = len(self.req_ids)
            if req_index >= self.max_num_reqs:
                raise RuntimeError(f"batch capacity {self.max_num_reqs} exceeded")
            self.req_ids.append(req_id)
            self.req_output_token_ids.append(request.output_token_ids)
        self.req_id_to_index[req_id] = req_index

        n_prompt = request.num_prompt_tokens
        if request.prompt_token_ids is not None and n_prompt:
            self.token_ids_cpu[req_index, :n_prompt] = request.prompt_token_ids
        out_toks = request.output_token_ids
        n_total = n_prompt + len(out_toks)
        if out_toks:
            self.token_ids_cpu[req_index, n_prompt:n_total] = out_toks
        self.num_prompt_tokens[req_index] = n_prompt
        self.prefill_len_np[req_index] = n_total
        self.num_tokens_no_spec[req_index] = n_total
        self.num_computed_tokens_cpu[req_index] = request.num_computed_tokens
        self.spec_token_ids[req_index] = []

        if request.generator is not None:
            self.generators[req_index] = request.generator
        else:
            _ = self.generators.pop(req_index, None)

        if request.sampling_params is not None:
            self.sampling_params[req_index] = request.sampling_params
            for proc in self.custom_logitsprocs:
                _ = proc.add_request(req_index, request.sampling_params)
        else:
            _ = self.sampling_params.pop(req_index, None)

        if request.pooling_params is not None:
            self.pooling_params[req_index] = request.pooling_params
            self.pooling_states[req_index] = PoolingStates()
        else:
            _ = self.pooling_params.pop(req_index, None)
            _ = self.pooling_states.pop(req_index, None)

        return req_index

    def remove_request(self, req_id: str) -> int | None:
        req_index = self.req_id_to_index.pop(req_id, None)
        if req_index is None:
            return None
        self.req_ids[req_index] = ""
        self.req_output_token_ids[req_index] = None
        self._removed.append(req_index)
        _ = self.generators.pop(req_index, None)
        _ = self.sampling_params.pop(req_index, None)
        _ = self.pooling_params.pop(req_index, None)
        if (state := self.pooling_states.pop(req_index, None)) is not None:
            state.clean()
        self.spec_token_ids[req_index] = []
        return req_index

    def condense(self) -> None:
        """Compact removed slots by moving trailing active rows into holes."""
        if not self._removed:
            return
        holes = sorted(self._removed)
        self._removed.clear()
        while self.req_ids and not self.req_ids[-1]:
            _ = self.req_ids.pop()
            _ = self.req_output_token_ids.pop()
        for hole in holes:
            while self.req_ids and not self.req_ids[-1]:
                _ = self.req_ids.pop()
                _ = self.req_output_token_ids.pop()
            if hole >= len(self.req_ids):
                break
            last = len(self.req_ids) - 1
            if last == hole:
                _ = self.req_ids.pop()
                _ = self.req_output_token_ids.pop()
                break
            moved_id = self.req_ids.pop()
            self.req_ids[hole] = moved_id
            self.req_output_token_ids[hole] = self.req_output_token_ids.pop()
            self.req_id_to_index[moved_id] = hole

            drafts = self.spec_token_ids[last]
            span = int(self.num_tokens_no_spec[last]) + len(drafts)
            if span:
                self.token_ids_cpu[hole, :span] = self.token_ids_cpu[last, :span]
            self.num_prompt_tokens[hole] = self.num_prompt_tokens[last]
            self.prefill_len_np[hole] = self.prefill_len_np[last]
            self.num_tokens_no_spec[hole] = self.num_tokens_no_spec[last]
            self.num_computed_tokens_cpu[hole] = self.num_computed_tokens_cpu[last]
            self.spec_token_ids[hole] = drafts
            self.spec_token_ids[last] = []

            if (gen := self.generators.pop(last, None)) is not None:
                self.generators[hole] = gen
            else:
                _ = self.generators.pop(hole, None)
            if (pp := self.pooling_params.pop(last, None)) is not None:
                self.pooling_params[hole] = pp
            else:
                _ = self.pooling_params.pop(hole, None)
            if (ps := self.pooling_states.pop(last, None)) is not None:
                self.pooling_states[hole] = ps
            else:
                _ = self.pooling_states.pop(hole, None)
            if (sp := self.sampling_params.pop(last, None)) is not None:
                self.sampling_params[hole] = sp
                for proc in self.custom_logitsprocs:
                    _ = proc.add_request(hole, sp)
            else:
                _ = self.sampling_params.pop(hole, None)

    def update_req_spec_token_ids(
        self, request: CachedRequestState, drafts: Mapping[str, list[int]]
    ) -> None:
        index = self.req_id_to_index[request.req_id]
        tokens = drafts.get(request.req_id, [])
        self.spec_token_ids[index] = list(tokens)
        request.prev_num_draft_len = len(tokens)
        if tokens:
            start = int(self.num_tokens_no_spec[index])
            self.token_ids_cpu[index, start : start + len(tokens)] = tokens

    def get_pooling_metadata(self) -> PoolingMetadata:
        num_reqs = len(self.req_ids)
        pooling_params = [self.pooling_params[i] for i in range(num_reqs)]
        pooling_states = [self.pooling_states[i] for i in range(num_reqs)]
        prompt_lens = self.num_prompt_tokens_cpu_tensor[:num_reqs]
        prompt_token_ids_cpu = None
        if any(params.requires_token_ids for params in pooling_params):
            max_prompt = int(prompt_lens.max().item()) if num_reqs else 0
            prompt_token_ids_cpu = torch.zeros((num_reqs, max_prompt), dtype=torch.int64)
            for i, params in enumerate(pooling_params):
                if params.requires_token_ids:
                    n = int(self.num_prompt_tokens[i])
                    prompt_token_ids_cpu[i, :n] = self.token_ids_cpu_tensor[i, :n].to(torch.int64)
        return PoolingMetadata(
            prompt_lens=prompt_lens,
            prompt_token_ids=None,
            prompt_token_ids_cpu=prompt_token_ids_cpu,
            pooling_params=pooling_params,
            pooling_states=pooling_states,
        )
