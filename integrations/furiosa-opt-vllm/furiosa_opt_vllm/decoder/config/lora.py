"""What a decoder serves of vLLM's LoRA options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import torch

from furiosa_opt_vllm.config import Contract

if TYPE_CHECKING:
    from vllm.config import LoRAConfig


# The projections the engine adds an adapter's updates to, in BF16, and the packed projections
# vLLM names instead of some of them.
PROJECTIONS: Final = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

PACKED: Final[Mapping[str, tuple[str, ...]]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}

LORA: Final[tuple[Contract[LoRAConfig], ...]] = (
    Contract(
        "lora_target_modules",
        lambda c: (
            c.target_modules is None
            or {name for target in c.target_modules for name in PACKED.get(target, (target,))}
            >= PROJECTIONS
        ),
        "applies LoRA to every attention and MLP projection together",
    ),
    Contract(
        "lora_dtype",
        lambda c: c.lora_dtype in ("auto", "bfloat16", torch.bfloat16),
        "keeps LoRA weights in bfloat16",
    ),
    *(
        Contract(option, lambda c, option=option: not getattr(c, option), requirement)
        for option, requirement in (
            ("fully_sharded_loras", "shards no LoRA computation"),
            ("default_mm_loras", "applies no LoRA per modality"),
            (
                "enable_tower_connector_lora",
                "applies no LoRA to vision towers or connectors",
            ),
            ("enable_mixed_moe_lora_format", "applies no LoRA to experts"),
            ("enable_moe_shared_loras", "applies no LoRA to experts"),
        )
    ),
    Contract(
        "max_lora_cls_labels",
        lambda c: c.max_lora_cls_labels is None,
        "applies no LoRA to classification heads",
    ),
)
