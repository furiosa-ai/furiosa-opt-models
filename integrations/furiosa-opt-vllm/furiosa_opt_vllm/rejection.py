"""Host speculative rejection sampler over target logits and draft tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from furiosa_opt_vllm.watermark import random_sample

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from vllm.v1.outputs import LogprobsLists

    from furiosa_opt_vllm.sampling import HostSampler
    from furiosa_opt_vllm.states import CachedRequestState, InputBatch


@dataclass(frozen=True, slots=True)
class RejectionSampler:
    """Host speculative rejection sampler over target logits and draft tokens."""

    sampler: HostSampler

    def sample(
        self,
        logits: torch.Tensor,
        rows: Sequence[int],
        batch: InputBatch,
        requests: Mapping[str, CachedRequestState],
    ) -> tuple[list[list[int]], LogprobsLists | None]:
        drafts_all = batch.spec_token_ids[: len(rows)]
        if any(count != len(tokens) + 1 for count, tokens in zip(rows, drafts_all, strict=True)):
            raise RuntimeError("a request's sampled rows must number one more than its drafts")
        row_map = [(b, pos) for b, count in enumerate(rows) for pos in range(count)]
        processed, greedy_flags = self.sampler.process_logits(logits, batch, requests, row_map)

        sampled_out: list[list[int]] = []
        kept_rows: list[int] = []
        kept_tokens: list[int] = []
        kept_batch: list[int] = []
        cu_gen = [0]
        offset = 0
        for batch_idx, (count, drafts) in enumerate(zip(rows, drafts_all, strict=True)):
            req_tokens: list[int] = []

            def keep(
                row: int, token: int, idx: int = batch_idx, out: list[int] = req_tokens
            ) -> None:
                kept_rows.append(row)
                kept_tokens.append(token)
                kept_batch.append(idx)
                out.append(token)

            gen = batch.generators.get(batch_idx)
            if greedy_flags[offset]:
                targets = processed[offset : offset + count].argmax(dim=-1).tolist()
                for pos, draft in enumerate(drafts):
                    target = int(targets[pos])
                    keep(offset + pos, target)
                    if target != draft:
                        break
                else:
                    keep(offset + len(drafts), int(targets[len(drafts)]))
            else:
                probs = processed[offset : offset + count].softmax(dim=-1, dtype=torch.float32)
                gens = {0: gen} if gen is not None else {}
                for pos, draft in enumerate(drafts):
                    u = float(torch.rand((), generator=gen))
                    if 0 <= draft < probs.shape[-1] and u < float(probs[pos, draft]):
                        keep(offset + pos, draft)
                    else:
                        residual = probs[pos : pos + 1]
                        if 0 <= draft < probs.shape[-1] and float(residual[0, draft]) > 0.0:
                            residual = residual.clone()
                            residual[0, draft] = 0.0
                        tok = int(random_sample(residual, gens, self.sampler.use_fp64_gumbel)[0])
                        keep(offset + pos, tok)
                        break
                else:
                    bonus = int(
                        random_sample(
                            probs[len(drafts) : len(drafts) + 1],
                            gens,
                            self.sampler.use_fp64_gumbel,
                        )[0]
                    )
                    keep(offset + len(drafts), bonus)
            sampled_out.append(req_tokens)
            cu_gen.append(cu_gen[-1] + len(req_tokens))
            offset += count

        rows_t = torch.tensor(kept_rows, dtype=torch.int64, device=logits.device)
        logprobs = self.sampler.build_logprobs(
            logits.index_select(0, rows_t),
            processed.index_select(0, rows_t),
            torch.tensor(kept_tokens, dtype=torch.int64, device=logits.device),
            batch,
            requests,
            kept_batch,
            cu_num_generated_tokens=cu_gen,
        )
        return sampled_out, logprobs
