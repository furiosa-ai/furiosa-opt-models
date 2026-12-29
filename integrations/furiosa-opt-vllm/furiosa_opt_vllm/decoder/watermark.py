"""Draw a server's watermark tokens on the host with vLLM's watermarker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.sample.ops.topk_topp_sampler import random_sample
from vllm.v1.watermarking import DualKeyGumbelWatermarker
from vllm.v1.worker.gpu.sample.watermark import repeated_context_mask

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.config.watermarking import WatermarkConfig
    from vllm.v1.watermarking import Watermarker
    from vllm.v1.worker.gpu_input_batch import InputBatch

    from furiosa_opt_vllm.decoder.state import State


@dataclass(frozen=True, slots=True)
class Watermark:
    """A server's watermark, whose race between two keys takes float64 noise if `fp64`, as vLLM's
    does under --use-fp64-gumbel."""

    watermarker: Watermarker
    config: WatermarkConfig
    fp64: bool

    def apply(self, logits: torch.Tensor, sampled: torch.Tensor, state: State) -> torch.Tensor:
        """The `sampled` tokens of the batch, with the watermark's drawn from the processed `logits`
        for each request that keeps it and samples at a temperature, unless its context repeats in
        the searched history."""
        batch = state.batch
        rows = torch.tensor(
            [
                row
                for row, req_id in enumerate(batch.req_ids)
                if (params := state.requests[req_id].sampling_params) is not None
                and params.watermarking
                and params.temperature != 0
            ],
            dtype=torch.int64,
        )
        contexts = self._contexts(batch, rows)
        if self.config.deduplicate_contexts != "none":
            prompted = self.config.deduplicate_contexts == "all"
            kept = ~repeated_context_mask(
                batch.token_ids_cpu_tensor,
                rows,
                batch.num_prompt_tokens_cpu_tensor,
                batch.num_tokens_no_spec_cpu_tensor,
                contexts,
                self.config.deduplicate_contexts_max_history,
                include_prompt=prompted,
                skip_partial_context=prompted,
            )
            rows, contexts = rows[kept], contexts[kept]
        generators = {
            index: batch.generators[row]
            for index, row in enumerate(rows.tolist())
            if row in batch.generators
        }
        return sampled.index_copy(0, rows, self._draw(logits[rows], contexts, generators))

    def _contexts(self, batch: InputBatch, rows: torch.Tensor) -> torch.Tensor:
        """The last generated tokens of each of `rows`, -1 before the first."""
        known = batch.num_tokens_no_spec_cpu_tensor[rows].long().unsqueeze(-1)
        positions = known + torch.arange(-self.config.context_width, 0)
        prompt = batch.num_prompt_tokens_cpu_tensor[rows].long().unsqueeze(-1)
        tokens = batch.token_ids_cpu_tensor[rows.unsqueeze(-1), positions.clamp(min=0)].long()
        return torch.where(positions >= prompt, tokens, -1)

    def _draw(
        self,
        logits: torch.Tensor,
        contexts: torch.Tensor,
        generators: Mapping[int, torch.Generator],
    ) -> torch.Tensor:
        match self.watermarker:
            # vLLM routes between two keys on its device sampler's random stream, which needs
            # Triton; with an alpha of 0 or 1 it draws the one key itself.
            case DualKeyGumbelWatermarker(alpha=alpha) as keys if 0 < alpha < 1:
                odds = torch.tensor([1 - alpha, alpha]).repeat(len(logits), 1)
                return torch.where(
                    random_sample(odds, dict(generators), self.fp64) == 1,
                    keys.target_watermarker.sample(logits, contexts).token_ids,
                    keys.draft_watermarker.sample(logits, contexts).token_ids,
                )
            case watermarker:
                return watermarker.sample(logits, contexts).token_ids
