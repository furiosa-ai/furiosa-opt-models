"""The configurations of the models that keep recurrent state, which declare the state layouts
SGLang sizes its linear-attention pools by."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Final, final

import torch
from sglang.srt.configs.mamba_utils import (
    BaseLinearStateParams,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)

from furiosa_opt_sglang import bindings

# The dtype of every recurrent state the engine keeps.
STATE: Final = Mamba2StateDType(conv=torch.float32, temporal=torch.float32)


class Attentionless:
    """The attention SGLang reads of a configuration none of whose layers attend."""

    # SGLang reads attention dimensions even when the attention layer list is empty.
    num_attention_heads: ClassVar[int] = 1
    num_key_value_heads: ClassVar[int] = 1

    @property
    def full_attention_layer_ids(self) -> list[int]:
        return []


@final
class MambaConfig(Attentionless, bindings.MambaConfig):
    @property
    def mamba2_cache_params(self) -> StateParameters:
        return StateParameters(
            layers=list(range(self.num_hidden_layers)),
            dtype=STATE,
            shape=StateShape(
                conv=[(self.intermediate_size, self.conv_kernel)],
                temporal=(self.intermediate_size, self.state_size),
            ),
        )


@final
class Mamba2Config(Attentionless, bindings.Mamba2Config):
    @property
    def mamba2_cache_params(self) -> Mamba2CacheParams:
        return Mamba2CacheParams(
            layers=list(range(self.num_hidden_layers)),
            dtype=STATE,
            shape=Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=self.expand * self.hidden_size,
                n_groups=self.n_groups,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                state_size=self.state_size,
                conv_kernel=self.conv_kernel,
            ),
        )


@final
class HybridConfig(bindings.HybridConfig):
    @property
    def full_attention_layer_ids(self) -> list[int]:
        return list(self.attn_layer_indices or [])

    @property
    def mamba2_cache_params(self) -> Mamba2CacheParams:
        def dimension(value: str | int | None, name: str) -> int:
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"hybrid state requires a positive integer {name}")
            return value

        return Mamba2CacheParams(
            layers=[
                layer
                for layer in range(self.num_hidden_layers)
                if layer not in self.full_attention_layer_ids
            ],
            dtype=STATE,
            shape=Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=dimension(self.mamba_expand, "mamba_expand") * self.hidden_size,
                n_groups=dimension(self.mamba_n_groups, "mamba_n_groups"),
                num_heads=dimension(self.mamba_n_heads, "mamba_n_heads"),
                head_dim=dimension(self.mamba_d_head, "mamba_d_head"),
                state_size=dimension(self.mamba_d_state, "mamba_d_state"),
                conv_kernel=dimension(self.mamba_d_conv, "mamba_d_conv"),
            ),
        )


@dataclass(kw_only=True, frozen=True)
class StateParameters(BaseLinearStateParams):
    shape: StateShape


@dataclass(kw_only=True, frozen=True)
class StateShape:
    conv: list[tuple[int, int]]
    temporal: tuple[int, int]
