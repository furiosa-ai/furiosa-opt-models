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

# The model types and architectures that alternate gated-delta recurrence and attention, whose state
# the plugin keeps outside vLLM's block pool.
GATED_DELTA: Final = (
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
)
GATED_DELTA_ARCHITECTURES: Final = (
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5ForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5MoeForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpForCausalLM",
)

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
