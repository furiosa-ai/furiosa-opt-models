"""TeaCache hook over stateless `Denoiser::{embed, blocks, head}` stages.

H3 probe, residual and reuse tensors stay in HBM. Only the two scalar L1 means cross to the host
for the framework's TeaCache polynomial and threshold decision.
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
from furiosa_opt_vllm.diffusion.minimax_h3 import Step
from furiosa_opt_vllm.diffusion.minimax_h3.runner import Adapter, Transformer, to_step

_TRANSFORMER = "MiniMaxH3DiTModel"
_HOOK = "teacache"
_CONTEXT = "teacache_positive"


@final
class Hook(TeaCacheHook):
    """Run stock TeaCache decisions over `Denoiser::{embed, blocks, head}` without engine state."""

    def __init__(self, config: TeaCacheConfig) -> None:
        super().__init__(config)

    @override
    def new_forward(
        self, module: nn.Module, *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if args:
            raise TypeError("transformer takes forward keyword arguments")
        if not isinstance(module, Transformer):
            raise TypeError("engine TeaCache requires a Transformer")
        denoiser, device = module.denoiser, module.npu
        step = Step.parse(**kwargs)
        metadata = module.conditioning(step)

        self.state_manager.set_context(_CONTEXT)
        state = cast("TeaCacheState", self.state_manager.get_state())
        hidden, time = denoiser.embed().forward(device, to_step(step, device), metadata)
        first, *rest = denoiser.blocks()
        hidden = first.forward(device, hidden, time, metadata)
        probe = hidden
        should_compute = self._should_compute_from_hbm_statistics(state, denoiser, device, probe)
        if state.previous_residual is None:
            should_compute = True
        if should_compute:
            # Without a cached residual, a failure below makes the next step compute in full.
            state.previous_modulated_input = None
            state.previous_residual = None
            for layer in rest:
                hidden = layer.forward(device, hidden, time, metadata)
            residual = denoiser.teacache_residual(device, hidden, probe)
        else:
            residual = state.previous_residual
            hidden = denoiser.teacache_reuse(device, probe, residual)
        result = module.to_host(denoiser.head().forward(device, hidden, time, metadata), step)
        state.previous_modulated_input = probe
        if should_compute:
            state.previous_residual = residual
        state.cnt += 1
        self._forward_cnt += 1
        return result

    def _should_compute_from_hbm_statistics(
        self,
        state: TeaCacheState,
        denoiser: engine.diffusion.Denoiser[engine.device.Dram],
        device: engine.Device,
        probe: engine.Tensor[engine.device.Dram],
    ) -> bool:
        """Apply vLLM-Omni's TeaCache decision to HBM-computed activation statistics."""
        if state.cnt == 0:
            state.accumulated_rel_l1_distance = 0.0
            return True
        previous = state.previous_modulated_input
        if previous is None:
            return True
        mean_diff, mean_previous = denoiser.teacache_statistics(device, probe, previous)
        # Torch's BF16 mean/division path rounds these scalar intermediates to BF16. The large
        # activation tensors never leave HBM; only these two scalar controls are materialized.
        mean_diff_scalar = torch.tensor(mean_diff, dtype=torch.bfloat16)
        mean_previous_scalar = torch.tensor(mean_previous, dtype=torch.bfloat16)
        rel_distance = (mean_diff_scalar / (mean_previous_scalar + 1e-8)).item()
        rescaled = float(self.rescale_func(rel_distance))
        state.accumulated_rel_l1_distance += abs(rescaled)
        rel_l1_thresh = self.config.rel_l1_thresh
        assert rel_l1_thresh is not None
        if state.accumulated_rel_l1_distance < rel_l1_thresh:
            return False
        state.accumulated_rel_l1_distance = 0.0
        return True

    @override
    def reset_state(self, module: nn.Module) -> nn.Module:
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
