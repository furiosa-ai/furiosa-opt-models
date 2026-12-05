"""Apply vLLM's watermark to eligible rows of a step's processed logits."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING, assert_never

import torch
from vllm.config.watermarking import derive_watermark_key
from vllm.v1.sample.ops.topk_topp_sampler import random_sample
from vllm.v1.worker.gpu.sample.watermark import repeated_context_mask

import furiosa_opt_engine as engine

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vllm.config.watermarking import WatermarkConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch


@dataclass(frozen=True, slots=True)
class DualKey:
    """The shared dual-key strategy and the framework's per-request key-choice stream."""

    strategy: engine.generation.DualKeyGumbelWatermark
    alpha: float
    fp64: bool

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, engine.generation.DualKeyGumbelWatermark):
            raise ValueError("dual-key watermark requires a shared dual-key strategy")
        if (
            not isinstance(self.alpha, Real)
            or isinstance(self.alpha, bool)
            or not isfinite(self.alpha)
            or not 0 < self.alpha < 1
        ):
            raise ValueError("dual-key alpha must be finite and between 0 and 1")
        if type(self.fp64) is not bool:
            raise ValueError("dual-key fp64 must be a boolean")


@dataclass(frozen=True, slots=True)
class Search:
    """The history searched for a row's context: the request's generated tokens, and its prompt
    with `prompt`, over the last `history` positions or, with `None`, all of them."""

    prompt: bool
    history: int | None

    def __post_init__(self) -> None:
        if type(self.prompt) is not bool:
            raise ValueError("watermark context search prompt flag must be a boolean")
        if self.history is not None and (
            not isinstance(self.history, int) or isinstance(self.history, bool) or self.history < 0
        ):
            raise ValueError("watermark context search history must be nonnegative or None")


@dataclass(frozen=True, slots=True)
class Marked:
    """The batch `rows` of a step that draw vLLM's watermark token, the context of each, and the
    seeded random `streams` of some, by their index in `rows`."""

    rows: torch.Tensor
    contexts: torch.Tensor
    streams: dict[int, torch.Generator]


@dataclass(frozen=True, slots=True)
class Watermark:
    """Translate vLLM's context search and key routing into shared Gumbel strategies."""

    keys: engine.generation.GumbelWatermark | DualKey
    search: Search | None

    def __post_init__(self) -> None:
        if not isinstance(self.keys, (DualKey, engine.generation.GumbelWatermark)):
            raise ValueError("watermark requires a supported shared Gumbel strategy")
        if self.search is not None and not isinstance(self.search, Search):
            raise ValueError("watermark context search must be a Search value or None")

    @property
    def width(self) -> int:
        if isinstance(self.keys, DualKey):
            return self.keys.strategy.context_width
        return self.keys.context_width

    @classmethod
    def parse(cls, config: WatermarkConfig, fp64: bool) -> Watermark:
        """The watermark vLLM's `config` describes, whose race between two keys takes float64
        noise if `fp64`, as vLLM's does under --use-fp64-gumbel."""
        match config.algorithm:
            case "gumbel":
                keys: engine.generation.GumbelWatermark | DualKey = (
                    engine.generation.GumbelWatermark(config.key, config.context_width)
                )
            case "dual_key_gumbel" if 0 < config.alpha < 1:
                keys = DualKey(
                    engine.generation.DualKeyGumbelWatermark(
                        derive_watermark_key(config.key, b"key_a"),
                        derive_watermark_key(config.key, b"key_b"),
                        config.context_width,
                    ),
                    config.alpha,
                    fp64,
                )
            case "dual_key_gumbel" if config.alpha == 0:
                keys = engine.generation.GumbelWatermark(
                    derive_watermark_key(config.key, b"key_a"), config.context_width
                )
            case "dual_key_gumbel" if config.alpha == 1:
                keys = engine.generation.GumbelWatermark(
                    derive_watermark_key(config.key, b"key_b"), config.context_width
                )
            case _:
                raise ValueError(
                    f"unsupported watermark configuration: {config.algorithm}, alpha={config.alpha}"
                )
        history = config.deduplicate_contexts_max_history
        match config.deduplicate_contexts:
            case "none":
                search = None
            case "single_turn":
                search = Search(prompt=False, history=history)
            case "all":
                search = Search(prompt=True, history=history)
            case _:
                assert_never(config.deduplicate_contexts)
        return cls(keys, search)

    def mark(self, batch: InputBatch, requests: Mapping[str, CachedRequestState]) -> Marked:
        """The rows of `batch` that draw the watermark: each request that keeps it and samples at a
        temperature, unless its context repeats in the searched history."""
        rows = torch.tensor(
            [
                row
                for row, req_id in enumerate(batch.req_ids)
                if (params := requests[req_id].sampling_params) is not None
                and params.watermarking
                and params.temperature != 0
            ],
            dtype=torch.int64,
        )
        # A row's context is its last `width` generated tokens, -1 before the first.
        width = self.width
        known = batch.num_tokens_no_spec_cpu_tensor[rows].long().unsqueeze(-1)
        positions = known + torch.arange(-width, 0)
        prompt = batch.num_prompt_tokens_cpu_tensor[rows].long().unsqueeze(-1)
        tokens = batch.token_ids_cpu_tensor[rows.unsqueeze(-1), positions.clamp(min=0)].long()
        contexts = torch.where(positions >= prompt, tokens, -1)
        match self.search:
            case None:
                pass
            case Search(prompt=searched, history=history):
                kept = ~repeated_context_mask(
                    batch.token_ids_cpu_tensor,
                    rows,
                    batch.num_prompt_tokens_cpu_tensor,
                    batch.num_tokens_no_spec_cpu_tensor,
                    contexts,
                    history,
                    include_prompt=searched,
                    skip_partial_context=searched,
                )
                rows, contexts = rows[kept], contexts[kept]
            case _:
                assert_never(self.search)
        # Sampling consumes the request generator before the dual-key routing draw. Keep its
        # mutable generator so apply() uses and advances that next draw, matching vLLM's stream.
        streams = (
            {
                index: batch.generators[int(row)]
                for index, row in enumerate(rows)
                if int(row) in batch.generators
            }
            if isinstance(self.keys, DualKey)
            else {}
        )
        return Marked(rows, contexts, streams)

    def apply(self, masked: torch.Tensor, sampled: torch.Tensor, marked: Marked) -> torch.Tensor:
        """Replace marked rows with the token selected by the shared watermark strategy."""
        if not len(marked.rows):
            return sampled
        logits = masked[marked.rows].detach().to(device="cpu", dtype=torch.float32).numpy()
        contexts = marked.contexts.detach().to(device="cpu").tolist()
        match self.keys:
            case DualKey(strategy=strategy, alpha=alpha, fp64=fp64):
                odds = torch.tensor([1 - alpha, alpha]).repeat(len(marked.rows), 1)
                choices = random_sample(odds, marked.streams, fp64).tolist()
                selected = strategy.apply(logits, contexts, [choice == 1 for choice in choices])
                tokens = torch.from_numpy(selected)
            case engine.generation.GumbelWatermark() as watermarker:
                selected = watermarker.apply(logits, contexts)
                tokens = torch.from_numpy(selected)
            case _:
                assert_never(self.keys)
        return sampled.index_copy(0, marked.rows, tokens)
