# pyright: reportImportCycles=false
"""Speculative decoding: the method vLLM's config asks for, and the step that accepts a draft prefix
as vLLM's rejection does and proposes the next drafts.

The platform and the runner, which run in different processes, both parse the method."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from importlib.util import find_spec
from itertools import accumulate
from typing import TYPE_CHECKING, Literal, TypeAlias, assert_never, cast

import torch
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.cpu.gumbel import gumbel_sample

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, refusing
from furiosa_opt_vllm.checkpoint import Source
from furiosa_opt_vllm.config import CACHE_DTYPES, Section
from furiosa_opt_vllm.decoder.config import shared
from furiosa_opt_vllm.decoder.inputs import Token
from furiosa_opt_vllm.decoder.sampling import build_logprobs, process_logits
from furiosa_opt_vllm.decoder.speculative.draft import mask_token
from furiosa_opt_vllm.decoder.speculative.drafter import (
    Drafter,
    NgramProposer,
    SuffixDecodingProposer,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig, VllmConfig
    from vllm.v1.outputs import LogprobsLists

    from furiosa_opt_vllm.config import Placement
    from furiosa_opt_vllm.decoder.config import Options
    from furiosa_opt_vllm.decoder.inputs import InputBatch

    # The ngram or suffix proposer, or a draft model.
    Speculative: TypeAlias = "Literal[Method.NGRAM, Method.SUFFIX] | Draft"
    Proposer: TypeAlias = NgramProposer | SuffixDecodingProposer | Drafter


def speculative(config: VllmConfig) -> Speculative | None:
    """The speculative method the admitted `config` asks for, with the settings it drafts with, or
    `None` without speculation; refuses a method the plugin does not serve."""
    settings = config.speculative_config
    if settings is None:
        return None
    match method := Method.parse(settings.method):
        case Method.NGRAM:
            return method
        case Method.SUFFIX:
            if find_spec("arctic_inference") is None:
                raise ImportError(
                    "suffix decoding requires arctic-inference (install furiosa-opt-vllm[suffix])"
                )
            return method
        case Method.MODEL:
            return Draft.parse(config, settings)
        case _:
            assert_never(method)


@dataclass(slots=True)
class Speculation:
    """The rejection of the scheduled drafts, beside the `proposer` of the next ones."""

    proposer: Proposer
    # The drafts proposed after the last sampled step, until vLLM takes them.
    drafts: DraftTokenIds | None = None

    @property
    def drafter(self) -> Drafter | None:
        """The draft model, whose weights and cache follow the target's."""
        return self.proposer if isinstance(self.proposer, Drafter) else None

    def accept(
        self, tokens: Mapping[str, Sequence[Token]], batch: InputBatch, device: engine.Device
    ) -> dict[str, list[int]]:
        """The tokens greedy rejection keeps of each request's argmax `tokens` on `device`, one per
        draft vLLM's `batch` holds for it and one more."""
        host = Token.read(tokens, device)
        return {
            req_id: accepted(host[req_id], batch.spec_token_ids[batch.req_id_to_index[req_id]])
            for req_id in batch.req_ids
            if req_id in host
        }

    def sample(
        self, logits: torch.Tensor, rows: Sequence[int], batch: InputBatch
    ) -> tuple[list[list[int]], LogprobsLists | None]:
        """Each request's tokens and their logprobs from its `rows` consecutive rows of
        `logits`, in batch order: one row per draft vLLM's batch holds for it, then one more. Keeps
        its accepted draft prefix and draws the recovery or bonus token after it."""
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
                    uniform[row] = float(
                        torch.rand((), generator=torch.Generator().manual_seed(seed))
                    )
                else:
                    unseeded.append(row)
            if unseeded:
                uniform[unseeded] = torch.rand(len(unseeded), dtype=torch.float32)
        accept_row = torch.where(
            is_greedy, recovered == drafts_flat, valid & (uniform < draft_probs)
        )
        starts = [0, *accumulate(rows)]
        sampled = [
            [*tokens[:kept], int(recovered[start + kept])]
            for start, tokens in zip(starts[:-1], drafts_all, strict=True)
            for kept in (
                next(
                    (k for k in range(len(tokens)) if not bool(accept_row[start + k])), len(tokens)
                ),
            )
        ]
        cu_gen = [0, *accumulate(map(len, sampled))]
        kept_rows = torch.tensor(
            [
                r
                for s, seq in zip(starts[:-1], sampled, strict=True)
                for r in range(s, s + len(seq))
            ],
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

    def retire(self, req_id: str) -> None:
        """Forget what a draft model's cache or the suffix tree holds of the live `req_id`."""
        match self.proposer:
            case NgramProposer():
                pass
            case SuffixDecodingProposer() | Drafter():
                self.proposer.retire(req_id)
            case _:
                assert_never(self.proposer)

    def propose(self, batch: InputBatch, sampled: list[list[int]], count: int) -> None:
        """Draft up to `count` tokens after each request's `sampled` tokens, in batch order, from
        vLLM's batch rows, which hold the sampled tokens."""
        match self.proposer:
            case NgramProposer() | SuffixDecodingProposer():
                drafts = self.proposer.propose(count, batch, sampled)
            case Drafter():
                drafts = self.proposer.propose(batch, sampled, count)
            case _:
                assert_never(self.proposer)
        self.drafts = DraftTokenIds(list(batch.req_ids), drafts)


def accepted(targets: Sequence[int], drafts: Sequence[int]) -> list[int]:
    """The tokens greedy rejection keeps from the greedy `targets` of a request's sampled rows,
    one per draft and one more: each draft's target while it equals the draft, then the first
    that differs or, after the last draft, the last row's."""
    pairs = enumerate(zip(targets[:-1], drafts, strict=True))
    kept = next((index for index, (target, draft) in pairs if target != draft), len(drafts))
    return list(targets[: kept + 1])


@dataclass(frozen=True, slots=True)
class Draft:
    """A draft model beside its target: checkpoint, placement, cache budget and context."""

    model: ModelConfig
    parallel: ParallelConfig
    # By default the draft model loads on the target's chips.
    placement: Placement | None
    download_dir: str | None
    # The engine's dtype name; `None` keeps the engine's.
    cache_dtype: str | None
    # The target's context length, to which drafting extends a request.
    max_model_len: int
    # Disjoint draft cache fraction; a colocated draft uses the target's resolved block budget.
    memory_utilization: float
    # The token a parallel draft model reads at each draft position after the first; `None` drafts
    # each position from the draft before it.
    mask: int | None

    @classmethod
    def parse(cls, config: VllmConfig, settings: SpeculativeConfig) -> Draft:
        """The draft model of the admitted `config`'s speculative `settings`, whose load config and
        cache dtype default to the target's; refuses a mask token outside its vocabulary, and a
        checkpoint the engine cannot load."""
        drafter, load = settings.draft_model_config, get_draft_load_config(config)
        draft = cls(
            model=drafter,
            parallel=settings.draft_parallel_config,
            placement=Section.parse(config).draft_placement,
            download_dir=load.download_dir,
            cache_dtype=CACHE_DTYPES[settings.kv_cache_dtype or config.cache_config.cache_dtype],
            max_model_len=config.model_config.max_model_len,
            memory_utilization=config.cache_config.resolved_gpu_memory_utilization,
            # vLLM refuses `true` for a draft model, whose checkpoint decides unless it is false.
            mask=None if settings.parallel_drafting is False else cls.parallel_mask(drafter),
        )
        with refusing("speculative_config.model"):
            _ = engine.CausalLM(draft.source.config(), **draft.options)
        return draft

    @property
    def source(self) -> Source:
        """The checkpoint of the draft model."""
        return Source.of(self.model, self.download_dir)

    @property
    def options(self) -> Options:
        """Keyword options of the draft model's engine root."""
        return shared(self.parallel, self.cache_dtype)

    @staticmethod
    def parallel_mask(model: ModelConfig) -> int | None:
        """The mask token `model` reads at the positions it drafts in parallel, none if its config
        names none. The engine reads no token ID, so one past the vocabulary would read other
        memory."""
        vocabulary = model.get_vocab_size()
        try:
            return mask_token(model.hf_config.to_dict(), vocabulary)
        except ValueError as error:
            raise Refused(
                "speculative_config.model",
                "requires a draft config whose mask token (dflash_config.mask_token_id, "
                + "mask_token_id, dspark_noise_token_id, pard_token or ptd_token_id) lies in "
                + f"the draft vocabulary of {vocabulary} tokens: {error}",
            ) from None


class Method(StrEnum):
    """A speculative method the plugin serves, under its vLLM name."""

    NGRAM = "ngram"
    SUFFIX = "suffix"
    MODEL = "draft_model"

    @classmethod
    def parse(cls, name: str | None) -> Method:
        """The method `name` names, refused unless the plugin serves it."""
        try:
            return cls(name)
        except ValueError:
            raise Refused(
                "speculative_config.method",
                "supports only the ngram, suffix and draft_model speculative methods",
            ) from None
