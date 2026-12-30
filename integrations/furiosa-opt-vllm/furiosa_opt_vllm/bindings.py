"""The names that vLLM, vLLM-Omni and their checkpoints give models, by which the plugin selects.

Only this module names a model: every other one asks for what a model does.
"""

from __future__ import annotations

from typing import Final, Literal, TypeAlias

# The model types that keep recurrent state, and those whose convolution state has a layout.
RECURRENT: Final = ("mamba", "mamba2", "bamba")
CONVOLUTIONAL: Final = ("mamba2", "bamba")

# The model type and architecture whose layers either attend or keep recurrent state.
HybridType: TypeAlias = Literal["bamba"]
HYBRID_TYPE: Final[HybridType] = "bamba"
HYBRID: Final = "BambaForCausalLM"

# The architecture whose media processor gives each patch row its position.
POSITIONED: Final = "Gemma4UnifiedForConditionalGeneration"

# vLLM-Omni's pipeline that the engine's components compute, and the class of its denoiser.
PIPELINE: Final = "MiniMaxH3Pipeline"
DENOISER: Final = "MiniMaxH3DiTModel"


def partition(path: str, task: str | None) -> str:
    """The partition of the `PIPELINE` checkpoint at `path` that serves `task`."""
    from vllm_omni.model_executor.models.minimax_h3.checkpoint import (
        resolve_minimax_h3_partition,
    )

    return resolve_minimax_h3_partition(path, task, auto_partition="fl2va")
