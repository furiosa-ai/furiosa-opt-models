"""Draw each request's next token on the host as vLLM's CPU sampler draws it, under a server's
watermark and a request's trace replay.

It draws from the scores of the vocabulary. A decoder call returns none yet, so startup and
`validate_request` refuse what needs it, and no step draws here until one does."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.cpu.gumbel import gumbel_sample
from vllm.v1.worker.cpu.logprob import compute_topk_scores
from vllm.v1.worker.cpu.sampler import CPUSamplingMaskTensors

from furiosa_opt_vllm.decoder.inputs import WatermarkSampler

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from vllm.v1.outputs import LogprobsLists, SamplingMaskLists

    from furiosa_opt_vllm.decoder.inputs import InputBatch, StepContext


@dataclass(frozen=True, slots=True)
class Sampling:
    """Host sampler drawing each request's next token through vLLM's `CPUSampler`."""

    def draw(
        self, scores: Mapping[str, torch.Tensor], batch: InputBatch
    ) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """The token of each request that `scores` gives a row of the vocabulary, the logprobs of
        every batch row, and its supports if vLLM asks for them."""
        if not scores:
            return {}, None, None
        ids = batch.req_ids
        # The sampler draws for every batch row: a request without scores takes a zero row, made
        # only for it.
        idle = torch.zeros(batch.req_states.vocab_size)
        logits = torch.stack([scores.get(req_id, idle) for req_id in ids])
        sampled = [int(req_id in scores) for req_id in ids]
        drawn, logprobs, masks = self.sample(logits, batch, sampled)
        kept = {req_id: row for req_id, row in zip(ids, drawn, strict=True) if req_id in scores}
        return kept, logprobs, masks

    def sample(
        self,
        logits: torch.Tensor,
        batch: InputBatch,
        sampled: Sequence[int] | None = None,
    ) -> tuple[list[list[int]], LogprobsLists | None, SamplingMaskLists | None]:
        """Each request's token from its one row of `logits`, in batch order, with trace replay,
        logprobs, and sampling masks when configured."""
        ctx = batch.step_context()
        processed = process_logits(batch, logits, ctx)
        if isinstance(batch.sampler, WatermarkSampler):
            tokens, processed = batch.sampler.draw(processed, ctx)
        else:
            states = batch.sampler.sampling_states
            tokens = gumbel_sample(
                processed,
                ctx.expanded_idx,
                states.temperature,
                states.seeds,
                ctx.pos,
                apply_temperature=False,
                is_drafting=False,
                use_fp64=batch.sampler.use_fp64_gumbel,
            )
        if batch.sampler.trace_replay_state is not None:
            batch.sampler.trace_replay_state.apply_trace(tokens, ctx.idx)
        masks = None
        if batch.sampler.return_sampling_mask:
            n = len(ctx.idx)
            counts = (
                torch.ones(n, dtype=torch.int32)
                if sampled is None
                else torch.tensor(sampled, dtype=torch.int32)
            )
            max_kept = int(np.max(batch.sampler.sampling_states.top_k_np[ctx.idx_np]))
            masks = CPUSamplingMaskTensors.from_logits(
                processed, torch.arange(n + 1, dtype=torch.int32), counts, max_kept
            ).tolists()
        logprobs = build_logprobs(batch, logits, processed, tokens, ctx)
        return [[int(t)] for t in cast("list[int]", tokens.tolist())], logprobs, masks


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
