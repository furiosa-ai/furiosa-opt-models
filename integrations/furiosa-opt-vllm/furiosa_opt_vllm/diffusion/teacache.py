"""Pure framework TeaCache hook over stateless `Denoiser::{embed, blocks, head}` stages.

The CFG-distilled pipeline uses only the positive context. All probe and residual state lives
in framework memory; the engine runs stateless device-tensor stages with no callbacks or cache.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast, final

import torch
from torch import nn
from torch.utils.dlpack import from_dlpack
from typing_extensions import override
from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook
from vllm_omni.diffusion.cache.teacache.state import TeaCacheState
from vllm_omni.diffusion.hooks import HookRegistry

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused, bindings
from furiosa_opt_vllm.diffusion.inputs import Step
from furiosa_opt_vllm.diffusion.runner import Adapter, Transformer

_HOOK = "teacache"
_CONTEXT = "teacache_positive"


def adopt(pipeline: nn.Module) -> None:
    """Replace the stock hook of each engine denoiser after the runner enables TeaCache.

    Preserve each config and registry's other hooks. Other architectures are untouched; an engine
    denoiser without its stock hook is an error.
    """
    replacements: list[tuple[HookRegistry, TeaCacheHook]] = []
    for module in pipeline.modules():
        if not isinstance(module, Adapter):
            continue
        registry = getattr(module, "_hook_registry", None)
        hook = registry.get_hook(_HOOK) if isinstance(registry, HookRegistry) else None
        configured = (
            isinstance(hook, TeaCacheHook) and hook.config.transformer_type == bindings.DENOISER
        )
        if type(module.skeleton).__name__ != bindings.DENOISER and not configured:
            continue
        if (
            not isinstance(registry, HookRegistry)
            or type(hook) is not TeaCacheHook
            or not configured
        ):
            raise RuntimeError("vLLM-Omni installed no TeaCache hook on the engine's denoiser")
        replacements.append((registry, hook))

    if not replacements:
        if type(pipeline).__name__ == bindings.PIPELINE:
            raise RuntimeError("vLLM-Omni installed no TeaCache hook on an engine adapter")
        return
    if getattr(pipeline, "partition", None) != bindings.CACHED:
        served = bindings.PARTITIONS[bindings.CACHED]
        raise Refused("cache_backend", f"caches denoising steps only of the {served} partition")

    for registry, hook in replacements:
        registry.remove_hook(_HOOK)
        registry.register_hook(_HOOK, Hook(hook.config))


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
        if not isinstance(module, Transformer):
            raise TypeError("engine TeaCache requires a Transformer")
        denoiser, device = module.denoiser, module.npu
        step = cast("Callable[..., Step]", Step.parse)(**kwargs)
        metadata = module.conditioning(step)

        self.state_manager.set_context(_CONTEXT)
        state = cast("TeaCacheState", self.state_manager.get_state())
        hidden, time = denoiser.embed().forward(device, step.to_engine(device), metadata)
        first, *rest = denoiser.blocks()
        hidden = first.forward(device, hidden, time, metadata)
        probe = from_dlpack(hidden.to_host(device)).clone()
        if self._should_compute_full_transformer(state, probe) or self._residual is None:
            # Without an anchor, a failure below makes the next step compute in full.
            state.previous_modulated_input = self._residual = None
            for layer in rest:
                hidden = layer.forward(device, hidden, time, metadata)
            residual = from_dlpack(hidden.to_host(device)) - probe
        else:
            residual = self._residual
            reused = engine.Tensor.from_dlpack((probe + residual).contiguous())
            _ = reused.to_device(device, out=hidden).wait()
        result = module.velocities(denoiser.head().forward(device, hidden, time, metadata), step)
        state.previous_modulated_input, self._residual = probe, residual
        state.cnt += 1
        self._forward_cnt += 1
        return result

    @override
    def reset_state(self, module: nn.Module) -> nn.Module:
        self._residual = None
        return super().reset_state(module)
