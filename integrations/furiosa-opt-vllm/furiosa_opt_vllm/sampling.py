"""Host-side PyTorch sampler and logprobs for Model Runner V2."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never

import numpy as np
import torch
from vllm.sampling_params import SamplingType
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from vllm.config.model import LogprobsMode
    from vllm.sampling_params import SamplingParams
    from vllm.v1.outputs import LogprobsLists

    from furiosa_opt_vllm.states import CachedRequestState, InputBatch


def compute_logprobs(logits: torch.Tensor) -> torch.Tensor:
    return logits.float().log_softmax(dim=-1)


def gather_logprobs(
    scores: torch.Tensor,
    num_logprobs: int,
    token_ids: torch.Tensor,
    *,
    token_id_lists: Sequence[Sequence[int] | None] | None = None,
    cu_num_generated_tokens: list[int] | None = None,
) -> LogprobsTensors:
    """Gather selected token scores, top-k or requested token scores, and 1-based ranks."""
    token_ids = token_ids.to(torch.int64)
    rows = scores.shape[0]
    selected = token_ids.unsqueeze(-1)
    max_custom = max((len(ids) for ids in (token_id_lists or ()) if ids), default=0)
    if max_custom == 0:
        if num_logprobs > 0:
            topk = torch.topk(scores, min(num_logprobs, scores.shape[-1]), dim=-1).indices
            ids = torch.cat((selected, topk), dim=-1)
        else:
            ids = selected
        valid_mask = None
    else:
        width = max(num_logprobs, max_custom)
        extra = torch.zeros((rows, width), dtype=torch.int64, device=scores.device)
        valid_mask = torch.zeros((rows, width + 1), dtype=torch.bool, device=scores.device)
        valid_mask[:, 0] = True
        if num_logprobs > 0:
            k = min(num_logprobs, scores.shape[-1])
            extra[:, :k] = torch.topk(scores, k, dim=-1).indices
            valid_mask[:, 1 : 1 + k] = True
        assert token_id_lists is not None
        for row, custom in enumerate(token_id_lists):
            if custom:
                _ = extra[row].zero_()
                extra[row, : len(custom)] = torch.tensor(
                    custom, dtype=torch.int64, device=scores.device
                )
                valid_mask[row, 1:] = False
                valid_mask[row, 1 : 1 + len(custom)] = True
        ids = torch.cat((selected, extra), dim=-1)
    vals = scores.gather(-1, ids).to(torch.float32)
    if valid_mask is not None:
        _ = vals.masked_fill_(~valid_mask, float("-inf"))
    ranks = (scores > vals[:, :1]).sum(dim=-1) + 1
    return LogprobsTensors(
        logprob_token_ids=ids,
        logprobs=vals,
        selected_token_ranks=ranks,
        cu_num_generated_tokens=cu_num_generated_tokens,
    )


def _apply_biases(
    row_logits: torch.Tensor,
    req: CachedRequestState,
    params: SamplingParams,
    extra_tokens: Sequence[int] = (),
) -> None:
    if params.allowed_token_ids:
        mask = torch.ones_like(row_logits, dtype=torch.bool)
        mask[params.allowed_token_ids] = False
        _ = row_logits.masked_fill_(mask, -torch.inf)
    if params.logit_bias:
        for token_id, bias in params.logit_bias.items():
            row_logits[token_id] += bias
    out_len = len(req.output_token_ids) + len(extra_tokens)
    if params.min_tokens > 0 and out_len < params.min_tokens and params.all_stop_token_ids:
        row_logits[list(params.all_stop_token_ids)] = -torch.inf
    if params.repetition_penalty != 1.0:
        seen = set(req.prompt_token_ids or ()) | set(req.output_token_ids) | set(extra_tokens)
        if seen:
            idx = torch.tensor(sorted(seen), dtype=torch.int64, device=row_logits.device)
            vals = row_logits[idx]
            row_logits[idx] = torch.where(
                vals > 0, vals / params.repetition_penalty, vals * params.repetition_penalty
            )
    if params.frequency_penalty != 0.0 or params.presence_penalty != 0.0:
        counts = Counter(req.output_token_ids)
        counts.update(extra_tokens)
        if counts:
            idx = torch.tensor(list(counts.keys()), dtype=torch.int64, device=row_logits.device)
            cnt = torch.tensor(list(counts.values()), dtype=torch.float32, device=row_logits.device)
            row_logits[idx] -= params.frequency_penalty * cnt + params.presence_penalty
    if params.bad_words_token_ids:
        history = [*(req.prompt_token_ids or ()), *req.output_token_ids, *extra_tokens]
        for bad in params.bad_words_token_ids:
            if not bad:
                continue
            if len(bad) == 1:
                row_logits[bad[0]] = -torch.inf
            else:
                prefix = bad[:-1]
                if len(history) >= len(prefix) and history[-len(prefix) :] == prefix:
                    row_logits[bad[-1]] = -torch.inf


@dataclass(frozen=True, slots=True)
class HostSampler:
    """Host PyTorch sampler for non-device-sampled rows, logprobs, replay, and watermarking."""

    logprobs_mode: LogprobsMode = "raw_logprobs"
    use_fp64_gumbel: bool = False

    def process_logits(
        self,
        logits: torch.Tensor,
        batch: InputBatch,
        requests: Mapping[str, CachedRequestState],
        row_map: Sequence[tuple[int, int]],
    ) -> tuple[torch.Tensor, list[bool]]:
        """Process `logits` on a float32 copy; returns `(processed, is_greedy_per_row)`."""
        processed = logits.float().clone()
        num_rows, vocab = processed.shape
        greedy_flags: list[bool] = []
        temps = torch.ones(num_rows, dtype=torch.float32)
        min_ps = torch.zeros(num_rows, dtype=torch.float32)
        top_ks = torch.full((num_rows,), vocab, dtype=torch.int32)
        top_ps = torch.ones(num_rows, dtype=torch.float32)
        has_temp = has_min_p = has_top_k = has_top_p = False

        for row, (batch_idx, local_pos) in enumerate(row_map):
            req = requests[batch.req_ids[batch_idx]]
            params = req.sampling_params
            if params is None:
                greedy_flags.append(True)
                continue
            extra = batch.spec_token_ids[batch_idx][:local_pos] if local_pos else ()
            _apply_biases(processed[row], req, params, extra)
            is_greedy = params.sampling_type == SamplingType.GREEDY or params.temperature == 0.0
            greedy_flags.append(is_greedy)
            if not is_greedy:
                if params.temperature != 1.0:
                    temps[row] = params.temperature
                    has_temp = True
                if params.min_p > 0.0:
                    min_ps[row] = params.min_p
                    has_min_p = True
                if 0 < params.top_k < vocab:
                    top_ks[row] = params.top_k
                    has_top_k = True
                if params.top_p < 1.0:
                    top_ps[row] = params.top_p
                    has_top_p = True

        if batch.custom_logitsprocs:
            idx_np = np.arange(len(batch.req_ids), dtype=np.int64)
            positions = torch.tensor(
                [int(batch.num_tokens_no_spec[b]) + p - 1 for b, p in row_map], dtype=torch.int64
            ).clamp(min=0)
            in_ids = torch.tensor(
                [
                    int(batch.token_ids_cpu[b, int(pos)])
                    for (b, _), pos in zip(row_map, positions, strict=True)
                ],
                dtype=torch.int32,
            )
            ctx = LogitsContext(
                expanded_idx_mapping=torch.tensor([b for b, _ in row_map], dtype=torch.int64),
                idx_mapping=torch.from_numpy(idx_np),
                idx_mapping_np=idx_np,
                expanded_local_pos=torch.tensor([p for _, p in row_map], dtype=torch.int32),
                input_ids=in_ids,
                pos=positions,
                seq_lens_upper_bound_np=batch.num_tokens_no_spec[: len(batch.req_ids)],
            )
            for proc in batch.custom_logitsprocs:
                proc.apply_staged_writes()
                processed = proc.apply(processed, ctx)

        if has_temp:
            _ = processed.div_(temps.unsqueeze(-1))
        if has_min_p:
            probs = processed.softmax(dim=-1, dtype=torch.float32)
            thresh = probs.amax(dim=-1, keepdim=True) * min_ps.unsqueeze(-1)
            _ = processed.masked_fill_(probs < thresh, -torch.inf)
        if has_top_k or has_top_p:
            processed = apply_top_k_top_p_pytorch(
                processed,
                top_ks if has_top_k else None,
                top_ps if has_top_p else None,
                allow_cpu_sync=True,
            )
        return processed, greedy_flags

    def build_logprobs(
        self,
        raw_logits: torch.Tensor,
        processed_logits: torch.Tensor,
        sampled_ids: torch.Tensor,
        batch: InputBatch,
        requests: Mapping[str, CachedRequestState],
        row_batch_indices: Sequence[int],
        cu_num_generated_tokens: list[int] | None = None,
    ) -> LogprobsLists | None:
        max_lp = -1
        custom_lists: list[Sequence[int] | None] = []
        has_custom = False
        for batch_idx in row_batch_indices:
            params = requests[batch.req_ids[batch_idx]].sampling_params
            if params is not None and params.logprobs is not None:
                max_lp = max(max_lp, params.logprobs)
            custom = params.logprob_token_ids if params is not None else None
            if custom:
                has_custom = True
            custom_lists.append(custom)
        if max_lp < 0 and not has_custom:
            return None
        match self.logprobs_mode:
            case "raw_logits":
                scores = raw_logits.float()
            case "raw_logprobs":
                scores = compute_logprobs(raw_logits)
            case "processed_logits":
                scores = processed_logits
            case "processed_logprobs":
                scores = compute_logprobs(processed_logits)
            case _:
                assert_never(self.logprobs_mode)
        return gather_logprobs(
            scores,
            max(max_lp, 0),
            sampled_ids,
            token_id_lists=custom_lists if has_custom else None,
            cu_num_generated_tokens=cu_num_generated_tokens,
        ).tolists()
