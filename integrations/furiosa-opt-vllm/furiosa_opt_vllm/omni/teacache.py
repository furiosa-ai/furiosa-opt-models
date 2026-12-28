"""Pure framework TeaCache hook over stateless `Denoiser::{embed, blocks, head}` stages.

The CFG-distilled H3 pipeline uses only the positive context. All probe and residual state lives
in framework memory; the engine runs stateless device-tensor stages with no callbacks or cache.
"""

from __future__ import annotations

from typing import cast, final

import torch
from torch import nn
from typing_extensions import override
from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.hook import (
    TeaCacheHook,
    _average_l1_stats_across_sp,  # pyright: ignore[reportPrivateUsage] -- retain the stock reduction.
)
from vllm_omni.diffusion.cache.teacache.state import TeaCacheState
from vllm_omni.diffusion.hooks import HookRegistry

import furiosa_opt_models as engine

from . import inputs as h3_inputs
from .components import Adapter

_TRANSFORMER = "MiniMaxH3DiTModel"
_HOOK = "teacache"
_CONTEXT = "teacache_positive"


def _adapter(module: nn.Module) -> Adapter:
    if not isinstance(module, Adapter):
        raise TypeError("engine TeaCache requires an Adapter")
    return module


@final
class Hook(TeaCacheHook):
    """Run stock TeaCache decisions over `Denoiser::{embed, blocks, head}` without engine state."""

    def __init__(self, config: TeaCacheConfig) -> None:
        super().__init__(config)
        self._residuals: dict[str, torch.Tensor] = {}

    @override
    def new_forward(
        self, module: nn.Module, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if args:
            raise TypeError("transformer takes forward keyword arguments")
        adapter = _adapter(module)
        denoiser = cast("engine.diffusion.Denoiser", adapter.component)
        device = adapter.npu
        step = h3_inputs.transformer_inputs(**kwargs)
        step_input = step.to_device(device)

        self.state_manager.set_context(_CONTEXT)
        state = cast(TeaCacheState, self.state_manager.get_state())
        blocks = denoiser.blocks()
        hidden, context = denoiser.embed().forward(device, step_input)
        if not blocks:
            output = denoiser.head().forward(device, hidden, context)
            result = step.select(output, device)
            state.cnt += 1
            self._forward_cnt += 1
            return result

        after_first = blocks[0].forward(device, hidden, context)
        probe = torch.from_dlpack(after_first.to_host(device)).clone()
        should_compute = self._decide(state, probe)
        if should_compute:
            # Clear any prior anchor before computing so a failure forces a fresh anchor next step.
            state.previous_modulated_input = None
            _ = self._residuals.pop(_CONTEXT, None)
            current = after_first
            for layer in blocks[1:]:
                current = layer.forward(device, current, context)
            final_host = torch.from_dlpack(current.to_host(device))
            residual = (final_host - probe).clone()
            output = denoiser.head().forward(device, current, context)
            result = step.select(output, device)
            state.previous_modulated_input = probe
            self._residuals[_CONTEXT] = residual
        else:
            reused = (probe + self._residuals[_CONTEXT]).contiguous()
            _ = engine.Tensor.from_dlpack(reused).to_device(device, out=after_first).wait()
            output = denoiser.head().forward(device, after_first, context)
            result = step.select(output, device)
            state.previous_modulated_input = probe

        state.cnt += 1
        self._forward_cnt += 1
        return result

    def _decide(self, state: TeaCacheState, probe: torch.Tensor) -> bool:
        previous = state.previous_modulated_input
        if state.cnt == 0 or previous is None or _CONTEXT not in self._residuals:
            state.accumulated_rel_l1_distance = 0.0
            return True

        mean_diff = (probe - previous).abs().mean()
        mean_prev = previous.abs().mean()
        mean_diff, mean_prev = _average_l1_stats_across_sp(mean_diff, mean_prev)
        rel_distance = (mean_diff / (mean_prev + 1e-8)).item()
        state.accumulated_rel_l1_distance += abs(float(self.rescale_func(rel_distance)))
        threshold = self.config.rel_l1_thresh
        assert threshold is not None
        if state.accumulated_rel_l1_distance < threshold:
            return False
        state.accumulated_rel_l1_distance = 0.0
        return True

    @override
    def reset_state(self, module: nn.Module) -> nn.Module:
        self._residuals.clear()
        return super().reset_state(module)


def adopt(pipeline: nn.Module) -> None:
    """Replace existing stock H3 hooks after the runner enables TeaCache.

    Preserve each config and registry's other hooks. Other architectures are
    untouched; a selected H3 adapter without its expected stock hook is an error.
    """
    replacements: list[tuple[HookRegistry, TeaCacheHook]] = []
    for module in pipeline.modules():
        if not isinstance(module, Adapter):
            continue
        registry = getattr(module, "_hook_registry", None)
        hook = registry.get_hook(_HOOK) if isinstance(registry, HookRegistry) else None
        configured_h3 = (
            isinstance(hook, TeaCacheHook) and hook.config.transformer_type == _TRANSFORMER
        )
        if type(module.skeleton).__name__ != _TRANSFORMER and not configured_h3:
            continue
        if (
            not isinstance(registry, HookRegistry)
            or type(hook) is not TeaCacheHook
            or not configured_h3
        ):
            raise RuntimeError("selected H3 Adapter has no stock MiniMaxH3DiTModel TeaCache hook")
        replacements.append((registry, hook))

    if not replacements:
        if type(pipeline).__name__ == "MiniMaxH3Pipeline":
            raise RuntimeError("selected H3 pipeline has no stock TeaCache hook on an Adapter")
        return
    if getattr(pipeline, "partition", None) != "fl2va":
        raise NotImplementedError("engine TeaCache requires the selected H3 FL2VA partition")

    for registry, hook in replacements:
        registry.remove_hook(_HOOK)
        registry.register_hook(_HOOK, Hook(hook.config))
