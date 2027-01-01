"""The names that SGLang and its checkpoints give models, by which the plugin selects.

Only this module and `diffusion.bindings`, whose framework modules are an optional extra, name a
model: every other one asks for what a model does.
"""

from __future__ import annotations

from typing import Final

# The configurations of the models that keep recurrent state; a hybrid's layers either attend or
# keep it.
from transformers import BambaConfig as HybridConfig
from transformers import Mamba2Config, MambaConfig

# The architecture of each model type that keeps recurrent state.
RECURRENT: Final = {
    "mamba": "MambaForCausalLM",
    "mamba2": "Mamba2ForCausalLM",
    "bamba": "BambaForCausalLM",
}

# The model types that alternate gated-delta recurrence and attention, whose state the plugin keeps
# outside SGLang's pools.
GATED_DELTA: Final = (
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
)

# The architecture and model type whose media processor gives each patch row its position.
POSITIONED: Final = "Gemma4UnifiedForConditionalGeneration"
POSITIONED_TYPE: Final = "gemma4_unified"

__all__ = [
    "GATED_DELTA",
    "POSITIONED",
    "POSITIONED_TYPE",
    "RECURRENT",
    "HybridConfig",
    "Mamba2Config",
    "MambaConfig",
]
