"""vLLM's model class of a hybrid attention and Mamba-2 checkpoint, which the platform registers so
that vLLM reads the checkpoint's recurrent state layout; vLLM builds no model of it."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, NoReturn, final

import torch
from pydantic import BaseModel, ConfigDict
from typing_extensions import override
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFuncCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsMambaPrefixCaching,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFunc


class Hybrid(BaseModel):
    """The fields of a Bamba config that size its recurrent state."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    model_type: Literal["bamba"]
    hidden_size: int
    mamba_expand: int
    mamba_n_groups: int
    mamba_n_heads: int
    mamba_d_head: int
    mamba_d_state: int
    mamba_d_conv: int


@final
class Bamba(torch.nn.Module, HasInnerState, IsHybrid, SupportsMambaPrefixCaching):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self._unbuilt()

    def _unbuilt(self) -> NoReturn:
        raise RuntimeError("this architecture requires the furiosa-opt-vllm model runner")

    @override
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        self._unbuilt()

    def embed_input_ids(self, _input_ids: torch.Tensor) -> torch.Tensor:
        self._unbuilt()

    def compute_logits(self, _hidden_states: torch.Tensor) -> torch.Tensor:
        self._unbuilt()

    @classmethod
    @override
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        """The convolution and recurrence state shapes of one tensor-parallel rank."""
        config = Hybrid.model_validate(vllm_config.model_config.hf_text_config.to_dict())
        return MambaStateShapeCalculator.mamba2_state_shape(
            tp_world_size=vllm_config.parallel_config.tensor_parallel_size,
            intermediate_size=config.mamba_expand * config.hidden_size,
            n_groups=config.mamba_n_groups,
            num_heads=config.mamba_n_heads,
            head_dim=config.mamba_d_head,
            state_size=config.mamba_d_state,
            conv_kernel=config.mamba_d_conv,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        # The platform pinned both cache dtypes to float32 at startup.
        return torch.float32, torch.float32

    @classmethod
    @override
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.mamba2_state_copy_func()
