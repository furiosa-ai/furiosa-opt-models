"""The names that vLLM, vLLM-Omni and their checkpoints give models, by which the plugin selects.

Only this module names a model: every other one asks for what a model does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, TypeAlias

if TYPE_CHECKING:
    from pathlib import Path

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


# The one commit of the `PIPELINE` checkpoint whose files the engine's components read, and the
# folder of each task group's components in it.
REVISION: Final = "42ed227ee7df40d41602854ae760620d6eb651fe"
PARTITIONS: Final = {"fl2va": "FL2VA", "ref2va": "Ref2VA"}
# The task group whose denoising steps vLLM-Omni's TeaCache has coefficients for.
CACHED: Final = "fl2va"


def partition(path: Path, task: str | None) -> Path:
    """The folder that serves `task` in the `PIPELINE` checkpoint at `path`, its root or one of its
    partitions."""
    from vllm_omni.model_executor.models.minimax_h3.checkpoint import resolve_minimax_h3_partition

    selected = resolve_minimax_h3_partition(str(path), task, auto_partition="fl2va")
    return (path.parent if path.name in PARTITIONS.values() else path) / PARTITIONS[selected]
