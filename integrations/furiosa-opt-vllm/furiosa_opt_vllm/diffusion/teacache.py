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
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook
from vllm_omni.diffusion.cache.teacache.state import TeaCacheState
from vllm_omni.diffusion.hooks import HookRegistry

import furiosa_opt_models as engine
from furiosa_opt_vllm.diffusion.adapter import Adapter, TransformerAdapter
from furiosa_opt_vllm.diffusion.inputs import transformer_inputs

_TRANSFORMER = "MiniMaxH3DiTModel"
_HOOK = "teacache"
_CONTEXT = "teacache_positive"


@final
class Hook(TeaCacheHook):
    """Run stock TeaCache decisions over `Denoiser::{embed, blocks, head}` without engine state."""

    def __init__(self, config: TeaCacheConfig) -> None:
        super().__init__(config)
        # What the blocks past the first added to its output at the last full step.
        self._residual: torch.Tensor | None = None

    @override
    def new_forward(
        self, module: nn.Module, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if args:
            raise TypeError("transformer takes forward keyword arguments")
        if not isinstance(module, TransformerAdapter):
            raise TypeError("engine TeaCache requires a TransformerAdapter")
        denoiser, device = module.denoiser, module.npu
        step = transformer_inputs(**kwargs)
        metadata = module.conditioning.prepare(step, denoiser, device)

        self.state_manager.set_context(_CONTEXT)
        state = cast("TeaCacheState", self.state_manager.get_state())
        hidden, time = denoiser.embed().forward(device, step.to_device(device), metadata)
        first, *rest = denoiser.blocks()
        hidden = first.forward(device, hidden, time, metadata)
        probe = torch.from_dlpack(hidden.to_host(device)).clone()
        if self._should_compute_full_transformer(state, probe) or self._residual is None:
            # Without an anchor, a failure below makes the next step compute in full.
            state.previous_modulated_input = self._residual = None
            for layer in rest:
                hidden = layer.forward(device, hidden, time, metadata)
            residual = torch.from_dlpack(hidden.to_host(device)) - probe
        else:
            residual = self._residual
            reused = engine.Tensor.from_dlpack((probe + residual).contiguous())
            _ = reused.to_device(device, out=hidden).wait()
        result = step.select(denoiser.head().forward(device, hidden, time, metadata), device)
        state.previous_modulated_input, self._residual = probe, residual
        state.cnt += 1
        self._forward_cnt += 1
        return result

    @override
    def reset_state(self, module: nn.Module) -> nn.Module:
        self._residual = None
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
