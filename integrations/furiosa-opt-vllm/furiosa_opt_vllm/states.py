"""Host-side request and batch state backed by vLLM's CPU Model Runner V2 primitives."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from typing import TYPE_CHECKING, cast, final

import numpy as np
import torch
from typing_extensions import override
from vllm.config import VllmConfig
from vllm.v1.pool.metadata import PoolingStates
from vllm.v1.watermarking import create_watermarker
from vllm.v1.worker.cpu.sampler import CPUSampler, CPUWatermarkSampler
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import NDArray
    from vllm.config.model import LogprobsMode
    from vllm.lora.request import LoRARequest
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import GrammarOutput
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
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int
    output_token_ids: list[int]
    prompt_embeds: torch.Tensor | None = None
    prompt_is_token_ids: list[bool] | None = None
    pooling_params: PoolingParams | None = None
    lora_request: LoRARequest | None = None
    generator: torch.Generator | None = None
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
        if idx < (n_prompt := self.num_prompt_tokens):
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


@dataclass(frozen=True, slots=True)
class _BufferView:
    gpu: torch.Tensor
    cpu: torch.Tensor
    np: NDArray[np.int32]
    dtype: torch.dtype
    device: torch.device
    num_rows: int


def _buffer(t: torch.Tensor) -> _BufferView:
    return _BufferView(t, t, t.numpy(), t.dtype, t.device, t.shape[0])


@dataclass(frozen=True, slots=True)
class _StateView:
    device: torch.device
    max_num_reqs: int
    vocab_size: int
    all_token_ids: _BufferView
    prompt_len: _BufferView
    prefill_len: _BufferView
    total_len: _BufferView


class WatermarkSampler(CPUWatermarkSampler):
    """`CPUWatermarkSampler` treating unset `watermarking=None` as enabled."""

    @override
    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        super().add_request(req_idx, sampling_params)
        self.watermarking_np[req_idx] = (
            sampling_params.watermarking is not False
            and sampling_params.trace_decode_token_ids is None
        )

    def draw(self, processed: torch.Tensor, ctx: StepContext) -> tuple[torch.Tensor, torch.Tensor]:
        return self._sample_random(
            processed, ctx.expanded_idx, ctx.idx_np, ctx.pos, None, None, False, False
        )


@final
class InputBatch:
    """Persistent host request slots and per-step active batch over vLLM's CPU MRV2 state."""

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
        device, config = torch.device("cpu"), vllm_config or VllmConfig()
        rs = self.req_states = CPURequestState(
            max_num_reqs, max_model_len, max_model_len, vocab_size, device
        )
        self.req_id_to_index: dict[str, int] = rs.req_id_to_index
        self.req_ids: list[str] = []
        self.token_ids_cpu: NDArray[np.int32] = rs.all_token_ids.numpy()
        self.num_tokens_no_spec: NDArray[np.int32] = rs.total_len.numpy()
        self.num_prompt_tokens: NDArray[np.int32] = rs.prompt_len_np
        self.num_computed_tokens_cpu: NDArray[np.int32] = rs.num_computed_tokens_np
        self.req_output_token_ids: list[list[int] | None] = [None] * max_num_reqs
        self.spec_token_ids: list[list[int]] = [[] for _ in range(max_num_reqs)]
        self.pooling_params: dict[int, PoolingParams] = {}
        self.pooling_states: dict[int, PoolingStates] = {}

        model = vllm_config.model_config if vllm_config is not None else None
        mode: LogprobsMode = logprobs_mode or (model.logprobs_mode if model else "raw_logprobs")
        wm = vllm_config.watermark_config if vllm_config is not None else None
        make = (
            partial(
                WatermarkSampler,
                create_watermarker(wm),
                deduplicate_contexts=wm.deduplicate_contexts,
                deduplicate_contexts_max_history=wm.deduplicate_contexts_max_history,
            )
            if wm is not None
            else CPUSampler
        )
        self.sampler: CPUSampler = make(
            config,
            max_num_reqs,
            vocab_size,
            device,
            rs,
            logprobs_mode=mode,
            use_fp64_gumbel=model.use_fp64_gumbel if model else False,
            enable_trace_replay=model.enable_trace_replay if model else False,
            return_sampling_mask=model.return_sampling_mask if model else False,
        )
        self.custom_logitsprocs: list[CustomLogitsProcessor] = []
        if vllm_config is not None:
            bufs = (rs.all_token_ids, rs.prompt_len, rs.prefill_len, rs.total_len)
            view = _StateView(device, max_num_reqs, vocab_size, *map(_buffer, bufs))
            custom = (model.logits_processors or ()) if model is not None else ()
            self.custom_logitsprocs = build_custom_logits_processors(
                vllm_config,
                cast("RequestState", cast("object", view)),
                is_pooling_model,
                custom_logitsprocs=custom,
            )
            self.sampler.logits_processors.extend(
                cast("list[CPULogitsProcessor]", cast("object", self.custom_logitsprocs))
            )

    def add_request(self, request: CachedRequestState) -> int:
        if not self.req_states.free_indices:
            raise RuntimeError(f"batch capacity {self.req_states.max_num_reqs} exceeded")
        n_prompt, params = request.num_prompt_tokens, request.sampling_params
        prompt = request.prompt_token_ids or [0] * n_prompt
        max_tok = (params.max_tokens or 0) if params is not None else 0
        self.req_states.add_request(
            request.req_id,
            n_prompt,
            [*prompt, *request.output_token_ids],
            request.num_computed_tokens,
            max_tok,
        )
        slot = self.req_id_to_index[request.req_id]
        self.req_ids.append(request.req_id)
        self.req_output_token_ids[slot], self.spec_token_ids[slot] = request.output_token_ids, []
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
        self.req_ids = [rid for rid in self.req_ids if rid != req_id]
        self.req_output_token_ids[slot], self.spec_token_ids[slot] = None, []
        _ = self.pooling_params.pop(slot, None)
        if (state := self.pooling_states.pop(slot, None)) is not None:
            state.clean()
        return slot

    def set_scheduled(self, req_ids: Iterable[str]) -> None:
        self.req_ids = list(req_ids)

    def update_req_spec_token_ids(
        self, request: CachedRequestState, drafts: Mapping[str, list[int]]
    ) -> None:
        slot = self.req_id_to_index[request.req_id]
        tokens = list(drafts.get(request.req_id, ()))
        self.spec_token_ids[slot], request.prev_num_draft_len = tokens, len(tokens)
        if tokens:
            start = int(self.num_tokens_no_spec[slot])
            self.token_ids_cpu[slot, start : start + len(tokens)] = tokens

    def step_context(self, rows: Sequence[int] | None = None) -> StepContext:
        for proc in self.custom_logitsprocs:
            proc.apply_staged_writes()
        idx_np = np.fromiter(
            (self.req_id_to_index[r] for r in self.req_ids), np.intp, len(self.req_ids)
        )
        idx = torch.from_numpy(idx_np)
        exp = idx if rows is None else idx.repeat_interleave(torch.tensor(rows, dtype=torch.int64))
        local_pos = (
            torch.zeros(len(idx_np), dtype=torch.int32)
            if rows is None
            else torch.cat([torch.arange(c, dtype=torch.int32) for c in rows])
        )
        rs = self.req_states
        pos = (rs.total_len[exp].to(torch.int64) + local_pos.to(torch.int64) - 1).clamp(min=0)
        input_ids = rs.all_token_ids[exp, pos.clamp(max=rs.max_model_len - 1)]
        return StepContext(
            idx_np, idx, exp, local_pos, pos, input_ids, self.num_tokens_no_spec[idx_np]
        )

    def apply_grammar(
        self, logits: torch.Tensor, row_counts: Sequence[int], grammar_output: GrammarOutput
    ) -> None:
        req_ids = grammar_output.structured_output_request_ids
        if not req_ids:
            return
        bitmask = grammar_output.grammar_bitmask
        assert bitmask.shape[0] % len(req_ids) == 0
        stride, dev = int(bitmask.shape[0]) // len(req_ids), logits.device
        pos = {req_id: i for i, req_id in enumerate(self.req_ids)}
        cu = torch.tensor([0, *accumulate(row_counts)], device=dev)
        req_idx = torch.tensor([pos[r] for r in req_ids], device=dev).repeat_interleave(stride)
        offsets = torch.arange(stride, device=dev).repeat(len(req_ids))
        starts = cu[req_idx]
        active = offsets < cu[req_idx + 1] - starts
        if not bool(active.any()):
            return
        rows = starts[active] + offsets[active]
        packed = torch.from_numpy(bitmask).to(dev)[active]
        tokens = torch.arange(logits.shape[1], device=dev)
        allowed = ((packed[:, tokens // 32] >> (tokens % 32)) & 1).bool()
        logits[rows] = logits[rows].masked_fill(~allowed, -torch.inf)
