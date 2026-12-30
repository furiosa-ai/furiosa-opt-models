"""The names that SGLang and its checkpoints give models, by which the plugin selects.

Only this module and `diffusion.bindings`, whose framework modules are an optional extra, name a
model: every other one asks for what a model does.
"""

from __future__ import annotations

from typing import Final

from transformers import BambaConfig as Hybrid

# The model types that keep recurrent state.
RECURRENT: Final = ("mamba", "mamba2", "bamba")

# The architecture of a `Hybrid` configuration, whose layers either attend or keep recurrent state.
HYBRID: Final = "BambaForCausalLM"

# The architecture and model type whose media processor gives each patch row its position.
POSITIONED: Final = "Gemma4UnifiedForConditionalGeneration"
POSITIONED_TYPE: Final = "gemma4_unified"

__all__ = ["HYBRID", "POSITIONED", "POSITIONED_TYPE", "RECURRENT", "Hybrid"]
