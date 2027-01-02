"""The H3 TeaCache control decision remains the pinned vLLM-Omni algorithm."""

from __future__ import annotations

from typing import Any

import torch
from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook
from vllm_omni.diffusion.cache.teacache.state import TeaCacheState

from furiosa_opt_vllm.diffusion.minimax_h3.teacache import Hook


class Statistics:
    def __init__(self, current: torch.Tensor, previous: torch.Tensor) -> None:
        self.current = current
        self.previous = previous

    def teacache_statistics(
        self, device: object, current: Any, previous: Any
    ) -> tuple[float, float]:
        del device, current, previous
        mean_diff = (self.current - self.previous).abs().mean()
        mean_previous = self.previous.abs().mean()
        return mean_diff.item(), mean_previous.item()


def test_hbm_scalar_decisions_match_pinned_teacache_hook() -> None:
    config = TeaCacheConfig(transformer_type="MiniMaxH3DiTModel")
    upstream = TeaCacheHook(config)
    engine_hook = Hook(config)
    upstream_state, engine_state = TeaCacheState(), TeaCacheState()
    generator = torch.Generator().manual_seed(170)
    values = [torch.randn((4, 8, 16), generator=generator).to(torch.bfloat16) for _ in range(12)]

    for index, current in enumerate(values):
        if index == 0:
            previous = current
        else:
            previous = values[index - 1]
        expected = upstream._should_compute_full_transformer(upstream_state, current)
        actual = engine_hook._should_compute_from_hbm_statistics(
            engine_state,
            Statistics(current, previous),
            object(),
            current,
        )
        assert actual is expected
        upstream_state.previous_modulated_input = current
        engine_state.previous_modulated_input = current
        upstream_state.cnt += 1
        engine_state.cnt += 1
        assert (
            engine_state.accumulated_rel_l1_distance == upstream_state.accumulated_rel_l1_distance
        )
