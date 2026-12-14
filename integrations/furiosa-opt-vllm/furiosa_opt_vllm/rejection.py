"""Host logit processing, logprob extraction, and speculative rejection sampling."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.cpu.gumbel import gumbel_sample
from vllm.v1.worker.cpu.logprob import compute_topk_scores

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.v1.outputs import LogprobsLists

    from furiosa_opt_vllm.states import InputBatch, StepContext


def process_logits(batch: InputBatch, logits: torch.Tensor, ctx: StepContext) -> torch.Tensor:
    """Apply sampler penalties and top-k/top-p while leaving greedy rows untouched."""
    if not np.any(batch.sampler.needs_logits_processing[ctx.idx_np]):
        return logits
    # Skip upstream apply_top_k_top_p, which dispatches to Triton when HAS_TRITON is set.
    processed = batch.sampler.apply_sampling_params(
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
    states = batch.sampler.sampling_states
    greedy = states.temperature[ctx.expanded_idx] == 0.0
    if bool(greedy.all()):
        return processed
    vocab = logits.shape[-1]
    top_k, top_p, _ = states.get_top_k_top_p(ctx.expanded_idx, ctx.idx_np, vocab)
    if top_k is None and top_p is None:
        return processed
    top_k = torch.where(greedy, vocab, top_k) if top_k is not None else None
    top_p = torch.where(greedy, 1.0, top_p) if top_p is not None else None
    return apply_top_k_top_p_pytorch(processed, top_k, top_p, allow_cpu_sync=True)


def build_logprobs(
    batch: InputBatch,
    raw: torch.Tensor,
    processed: torch.Tensor,
    sampled: torch.Tensor,
    ctx: StepContext,
    *,
    expanded_idx: torch.Tensor | None = None,
    cu_num_logits: list[int] | None = None,
) -> LogprobsLists | None:
    """Compute top-k or requested token logprobs through `batch.sampler`'s native CPU path."""
    if (dims := batch.sampler.get_logprobs_dims(ctx.idx_np)) is None:
        return None
    mode = batch.sampler.logprobs_mode
    lp = batch.sampler.logprob_token_ids_state
    return compute_topk_scores(
        processed if mode in PROCESSED_LOGPROBS_MODES else raw,
        dims[0],
        sampled,
        cu_num_logits,
        num_per_req_token_ids=lp.num_token_ids,
        per_req_token_ids=lp.token_ids,
        expanded_idx_mapping=ctx.expanded_idx if expanded_idx is None else expanded_idx,
        max_per_req_token_ids=dims[1],
        logits_mode=mode in ("raw_logits", "processed_logits"),
    ).tolists()


def reject(
    logits: torch.Tensor, rows: Sequence[int], batch: InputBatch
) -> tuple[list[list[int]], LogprobsLists | None]:
    """Accept each request's matching draft prefix and draw a recovery or bonus token."""
    drafts_all = [batch.spec_token_ids[batch.req_id_to_index[rid]] for rid in batch.req_ids]
    if any(count != len(tokens) + 1 for count, tokens in zip(rows, drafts_all, strict=True)):
        raise RuntimeError("a request's sampled rows must number one more than its drafts")
    ctx = batch.step_context(rows)
    processed = process_logits(batch, logits, ctx)
    vocab = processed.shape[-1]
    states = batch.sampler.sampling_states
    is_greedy = states.temperature[ctx.expanded_idx] == 0.0
    drafts_flat = torch.tensor(
        [tok for tokens in drafts_all for tok in (*tokens, -1)], dtype=torch.int64
    )
    valid = (drafts_flat >= 0) & (drafts_flat < vocab)
    safe = drafts_flat.clamp(0, vocab - 1)
    probs = processed.softmax(dim=-1, dtype=torch.float32)
    draft_probs = torch.where(valid, probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1), 0.0)
    mask = (~is_greedy) & valid & (draft_probs < 1.0)
    recovery = processed.clone() if bool(mask.any()) else processed
    if bool(mask.any()):
        recovery[mask, safe[mask]] = -torch.inf
    recovered = gumbel_sample(
        recovery,
        ctx.expanded_idx,
        states.temperature,
        states.seeds,
        ctx.pos,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=batch.sampler.use_fp64_gumbel,
    )
    uniform = torch.zeros(len(drafts_flat), dtype=torch.float32)
    stochastic = (~is_greedy) & valid
    if bool(stochastic.any()):
        unseeded: list[int] = []
        for row in cast("list[int]", stochastic.nonzero().flatten().tolist()):
            slot = int(ctx.expanded_idx[row])
            if states.seeds_set[slot]:
                seed = (int(states.seeds_np[slot]) ^ (int(ctx.pos[row]) * 0x9E3779B9)) & (
                    (1 << 63) - 1
                )
                uniform[row] = float(torch.rand((), generator=torch.Generator().manual_seed(seed)))
            else:
                unseeded.append(row)
        if unseeded:
            uniform[unseeded] = torch.rand(len(unseeded), dtype=torch.float32)
    accept_row = torch.where(is_greedy, recovered == drafts_flat, valid & (uniform < draft_probs))
    starts = [0, *accumulate(rows)]
    sampled = [
        [*tokens[:kept], int(recovered[start + kept])]
        for start, tokens in zip(starts[:-1], drafts_all, strict=True)
        for kept in (
            next((k for k in range(len(tokens)) if not bool(accept_row[start + k])), len(tokens)),
        )
    ]
    cu_gen = [0, *accumulate(map(len, sampled))]
    kept_rows = torch.tensor(
        [r for s, seq in zip(starts[:-1], sampled, strict=True) for r in range(s, s + len(seq))],
        dtype=torch.int64,
    )
    kept_tokens = torch.tensor([t for seq in sampled for t in seq], dtype=torch.int64)
    logprobs = build_logprobs(
        batch,
        logits.index_select(0, kept_rows),
        processed.index_select(0, kept_rows),
        kept_tokens,
        ctx,
        expanded_idx=ctx.expanded_idx.index_select(0, kept_rows),
        cu_num_logits=cu_gen,
    )
    return sampled, logprobs
