"""Host-side request and batch state backed by vLLM's CPU Model Runner V2 primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, final

import numpy as np
import torch
from typing_extensions import override
from vllm.config import VllmConfig
from vllm.v1.pool.metadata import PoolingStates
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.watermarking import create_watermarker
from vllm.v1.worker.cpu.sampler import CPUSampler, CPUWatermarkSampler
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray
    from vllm.config.model import LogprobsMode
    from vllm.lora.request import LoRARequest
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.cpu.logits_processors import LogitsProcessor as CPULogitsProcessor
    from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor as CustomLogitsProcessor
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
        return self.prompt_embeds.shape[0] if self.prompt_embeds is not None else 0

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + len(self.output_token_ids)

    def get_token_id(self, idx: int) -> int:
        n_prompt = self.num_prompt_tokens
        if idx < n_prompt:
            return self.prompt_token_ids[idx] if self.prompt_token_ids is not None else -1
        offset = idx - n_prompt
        return self.output_token_ids[offset] if 0 <= offset < len(self.output_token_ids) else -1


@dataclass(frozen=True, slots=True)
class StepContext:
    """Per-step indexing views into `CPURequestState` for sampling and rejection."""

    idx_np: NDArray[np.intp]
    idx: torch.Tensor
    expanded_idx: torch.Tensor
    local_pos: torch.Tensor
    pos: torch.Tensor
    input_ids: torch.Tensor
    seq_lens_ub: NDArray[np.int32]


class WatermarkSampler(CPUWatermarkSampler):
    """`CPUWatermarkSampler` treating unset `watermarking=None` as enabled."""

    @override
    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        super().add_request(req_idx, sampling_params)
        self.watermarking_np[req_idx] = sampling_params.watermarking is not False

    def draw(self, processed: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        return self._sample_random(
            processed, ctx.expanded_idx, ctx.idx_np, ctx.pos, None, None, False, False
        )


@final
class InputBatch:
    """Thin host batch view composing vLLM's `CPURequestState` and `CPUSampler`."""

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        vocab_size: int,
        *,
        vllm_config: VllmConfig | None = None,
        is_pooling_model: bool = False,
        logprobs_mode: LogprobsMode | None = None,
    ) -> None:
        device = torch.device("cpu")
        config = vllm_config or VllmConfig()
        self.req_states = CPURequestState(
            max_num_reqs, max_model_len, max_model_len, vocab_size, device
        )
        # Shared zero-copy host views over `CPURequestState`.
        self.req_id_to_index: dict[str, int] = self.req_states.req_id_to_index
        self.token_ids_cpu: NDArray[np.int32] = self.req_states.all_token_ids.numpy()
        self.num_tokens_no_spec: NDArray[np.int32] = self.req_states.total_len.numpy()
        self.num_prompt_tokens: NDArray[np.int32] = self.req_states.prompt_len_np
        self.num_computed_tokens_cpu: NDArray[np.int32] = self.req_states.num_computed_tokens_np
        self.req_output_token_ids: list[list[int] | None] = [None] * max_num_reqs
        self.spec_token_ids: list[list[int]] = [[] for _ in range(max_num_reqs)]
        self.pooling_params: dict[int, PoolingParams] = {}
        self.pooling_states: dict[int, PoolingStates] = {}

        model = vllm_config.model_config if vllm_config is not None else None
        mode: LogprobsMode = logprobs_mode or (model.logprobs_mode if model else "raw_logprobs")
        fp64 = model.use_fp64_gumbel if model else False
        wm = vllm_config.watermark_config if vllm_config is not None else None
        common = (config, max_num_reqs, vocab_size, device, self.req_states)
        self.sampler: CPUSampler = (
            WatermarkSampler(
                create_watermarker(wm),
                *common,
                logprobs_mode=mode,
                use_fp64_gumbel=fp64,
                deduplicate_contexts=wm.deduplicate_contexts,
                deduplicate_contexts_max_history=wm.deduplicate_contexts_max_history,
            )
            if wm is not None
            else CPUSampler(*common, logprobs_mode=mode, use_fp64_gumbel=fp64)
        )
        custom = model.logits_processors if model is not None else None
        self.custom_logitsprocs: list[CustomLogitsProcessor] = (
            build_custom_logits_processors(
                vllm_config,
                cast("RequestState", cast("object", self.req_states)),
                is_pooling_model,
                custom_logitsprocs=custom,
            )
            if vllm_config is not None and not is_pooling_model and custom
            else []
        )
        if self.custom_logitsprocs:
            self.sampler.logits_processors.extend(
                cast("list[CPULogitsProcessor]", cast("object", self.custom_logitsprocs))
            )

    @property
    def req_ids(self) -> list[str]:
        return list(self.req_id_to_index)

    def add_request(self, request: CachedRequestState) -> int:
        if not self.req_states.free_indices:
            raise RuntimeError(f"batch capacity {self.req_states.max_num_reqs} exceeded")
        n_prompt = request.num_prompt_tokens
        prompt = (
            request.prompt_token_ids if request.prompt_token_ids is not None else [0] * n_prompt
        )
        params = request.sampling_params
        self.req_states.add_request(
            request.req_id,
            n_prompt,
            [*prompt, *request.output_token_ids],
            request.num_computed_tokens,
            (params.max_tokens or 0) if params is not None else 0,
        )
        slot = self.req_id_to_index[request.req_id]
        self.req_output_token_ids[slot] = request.output_token_ids
        self.spec_token_ids[slot] = []
        if params is not None:
            self.sampler.add_request(slot, params)
        if request.pooling_params is not None:
            self.pooling_params[slot] = request.pooling_params
            self.pooling_states[slot] = PoolingStates()
        else:
            _ = self.pooling_params.pop(slot, None)
            _ = self.pooling_states.pop(slot, None)
        return slot

    def remove_request(self, req_id: str) -> int | None:
        if (slot := self.req_states.remove_request(req_id)) is None:
            return None
        self.req_output_token_ids[slot] = None
        self.spec_token_ids[slot] = []
        _ = self.pooling_params.pop(slot, None)
        if (state := self.pooling_states.pop(slot, None)) is not None:
            state.clean()
        return slot

    def update_req_spec_token_ids(
        self, request: CachedRequestState, drafts: Mapping[str, list[int]]
    ) -> None:
        slot = self.req_id_to_index[request.req_id]
        tokens = list(drafts.get(request.req_id, ()))
        self.spec_token_ids[slot] = tokens
        request.prev_num_draft_len = len(tokens)
        if tokens:
            start = int(self.num_tokens_no_spec[slot])
            self.token_ids_cpu[slot, start : start + len(tokens)] = tokens

    def step_context(self, rows: Sequence[int] | None = None) -> StepContext:
        """Build per-step slot indices and input positions for `CPUSampler`."""
        for proc in self.custom_logitsprocs:
            proc.apply_staged_writes()
        idx_np = np.fromiter(
            self.req_id_to_index.values(), dtype=np.intp, count=len(self.req_id_to_index)
        )
        idx = torch.from_numpy(idx_np)
        exp_idx = (
            idx if rows is None else idx.repeat_interleave(torch.tensor(rows, dtype=torch.int64))
        )
        local_pos = (
            torch.zeros(len(idx_np), dtype=torch.int32)
            if rows is None
            else torch.cat([torch.arange(c, dtype=torch.int32) for c in rows])
        )
        pos = (
            self.req_states.total_len[exp_idx].to(torch.int64) + local_pos.to(torch.int64) - 1
        ).clamp(min=0)
        input_ids = self.req_states.all_token_ids[
            exp_idx, pos.clamp(max=self.req_states.max_model_len - 1)
        ]
        return StepContext(
            idx_np, idx, exp_idx, local_pos, pos, input_ids, self.num_tokens_no_spec[idx_np]
        )

    def process(self, logits: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        """Apply processors, penalties, temperature, min_p, and PyTorch top-k/top-p."""
        processed = self.sampler.apply_sampling_params(
            logits,
            ctx.expanded_idx,
            ctx.idx,
            ctx.idx_np,
            ctx.pos,
            ctx.input_ids,
            ctx.local_pos,
            ctx.seq_lens_ub,
            skip_top_k_top_p=True,
        )
        top_k, top_p, _ = self.sampler.sampling_states.get_top_k_top_p(
            ctx.expanded_idx, ctx.idx_np, logits.shape[-1]
        )
        if top_k is None and top_p is None:
            return processed
        if processed is logits:
            processed = processed.float().clone()
        return apply_top_k_top_p_pytorch(processed, top_k, top_p, allow_cpu_sync=True)
