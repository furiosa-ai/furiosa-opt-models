"""The caches of a decoder as vLLM pages them: the spec vLLM keeps of each layer, the memory the
caches may take and the blocks that fit it, the blocks a copy to or from host memory moves at once,
and the recurrent state layout of a hybrid checkpoint."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, ClassVar, Final, NoReturn, final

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
from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.kv_cache_layout import KVCacheLayout

import furiosa_opt_models as engine
from furiosa_opt_vllm.bindings import HybridType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFunc
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheSpec

    from furiosa_opt_vllm.decoder.runner import Decoder


# The layouts in which each layer's blocks fill one contiguous range, as a layer's view reads them.
LAYOUTS: Final = tuple(
    layout.name for layout in KVCacheLayout if layout.is_layer_compact and layout.is_block_compact
)


def describe(config: VllmConfig, decoder: Decoder) -> dict[str, KVCacheSpec]:
    """vLLM's spec of each layer `decoder` caches, whose blocks take the bytes the engine pages."""
    model, limits = config.model_config, decoder.model.spec
    dtype: torch.dtype = getattr(torch, limits.kv_cache)
    specs: dict[str, KVCacheSpec] = {}
    for cache in limits.cache:
        match cache:
            case engine.decoder.cache.Spec.Paged(
                layers, block_size, page, engine.decoder.cache.Window.Full()
            ):
                spec = FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=model.get_num_kv_heads(config.parallel_config),
                    head_size=model.get_head_size(),
                    dtype=dtype,
                )
            case _:
                raise NotImplementedError("the plugin pages only full-history attention caches")
        if spec.page_size_bytes != page:
            raise ValueError(f"the engine pages {page} bytes a block, vLLM {spec.page_size_bytes}")
        specs |= {f"layers.{index}": spec for index in layers}
    return specs


def allocate(
    config: VllmConfig, decoder: Decoder, assigned: KVCacheConfig
) -> list[engine.decoder.Cache]:
    """The caches of `decoder` in the blocks vLLM `assigned`, once its groups hold the specs
    `describe` gave it."""
    expected, caches = describe(config, decoder), decoder.model.spec.cache
    groups = assigned.kv_cache_groups
    # A request names its blocks cache by cache, as vLLM's block tables list its groups.
    if [set(group.layer_names) for group in groups] != [
        {f"layers.{index}" for index in cache.layers} for cache in caches
    ]:
        raise ValueError("vLLM's cache groups differ from the loaded model's")
    if assigned.num_blocks <= 0:
        raise ValueError("the scheduler must allocate at least one cache block")
    if any(
        layer_spec(group, name) != expected[name] for group in groups for name in group.layer_names
    ):
        raise ValueError("vLLM's cache spec differs from the loaded model's")
    return [engine.decoder.Cache(cache, decoder.device, assigned.num_blocks) for cache in caches]


def layer_spec(group: KVCacheGroupSpec, layer: str) -> KVCacheSpec:
    """The cache spec vLLM assigned to `layer` within `group`."""
    match group.kv_cache_spec:
        case UniformTypeKVCacheSpecs(kv_cache_specs=specs):
            return specs[layer]
        case shared:
            return shared


def budget(device: engine.Device, utilization: float) -> int:
    """Bytes a chip of `device` has left for caches while the share of its memory past `utilization`
    stays free."""
    if not 0.0 <= utilization <= 1.0:
        raise ValueError(f"memory utilization must be in 0..1, not {utilization!r}")
    headroom = device.capacity - int(device.capacity * utilization)
    return max(0, device.available - headroom)


def block_bytes(caches: Sequence[engine.decoder.cache.Spec]) -> int:
    """Bytes per chip that one block of every cache of `caches` takes together."""
    return sum(cache.total_entry_bytes for cache in caches)


def fit(caches: Sequence[engine.decoder.cache.Spec], memory: int) -> int:
    """Blocks each cache of `caches` may hold when they share `memory` bytes per chip."""
    return min(memory // block_bytes(caches), *(cache.capacity for cache in caches))


def runs(device: list[int], host: list[int], chips: int) -> list[tuple[int, int, int]]:
    """`device` blocks beside the `host` rows they move to or from, as `(block, row, length)`
    runs that each move in one copy: blocks and rows that both step by one. A copy moves each
    chip's part of its blocks in turn while a row holds every chip's part of one block, so on more
    than one chip a run is one block."""
    starts = [
        i
        for i in range(len(device))
        if i == 0 or chips > 1 or (device[i] - device[i - 1], host[i] - host[i - 1]) != (1, 1)
    ]
    return [
        (device[start], host[start], end - start) for start, end in pairwise([*starts, len(device)])
    ]


class Recurrence(BaseModel):
    """The fields of a hybrid config that size its recurrent state."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    model_type: HybridType
    hidden_size: int
    mamba_expand: int
    mamba_n_groups: int
    mamba_n_heads: int
    mamba_d_head: int
    mamba_d_state: int
    mamba_d_conv: int


@final
class Hybrid(torch.nn.Module, HasInnerState, IsHybrid, SupportsMambaPrefixCaching):
    """vLLM's model class of a hybrid attention and Mamba-2 checkpoint, which the platform registers
    so that vLLM reads the checkpoint's recurrent state layout; vLLM builds no model of it."""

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
        config = Recurrence.model_validate(vllm_config.model_config.hf_text_config.to_dict())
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
