"""The caches of a decoder as vLLM pages them: the spec vLLM keeps of each layer, the memory the
caches may take and the blocks that fit it, and the recurrent state layout of a hybrid
checkpoint."""

from __future__ import annotations

from dataclasses import replace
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
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from furiosa_opt_vllm.decoder.model import Decoder

# The layouts in which each layer's blocks fill one contiguous range, as a layer's view reads them.
LAYOUTS: Final = tuple(
    layout.name for layout in KVCacheLayout if layout.is_layer_compact and layout.is_block_compact
)


def paged(
    caches: Sequence[engine.decoder.cache.Spec],
) -> list[engine.decoder.cache.Spec]:
    """The caches of `caches` whose blocks vLLM's block tables number; a recurrent one holds an
    entry for each running request instead."""
    return [spec for spec in caches if not isinstance(spec, engine.decoder.cache.Spec.Recurrent)]


def describe(config: VllmConfig, decoder: Decoder) -> dict[str, KVCacheSpec]:
    """vLLM's spec of each layer `decoder` pages, whose blocks take the bytes the engine pages."""
    model, limits = config.model_config, decoder.model.spec
    dtype: torch.dtype = getattr(torch, limits.kv_cache)
    specs: dict[str, KVCacheSpec] = {}
    for cache in paged(limits.cache):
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
                # Indexed attention keeps a key of its index beside each token's keys and values.
                if index := getattr(model.hf_text_config, "indexer_head_dim", 0):
                    size = spec.page_size_bytes + block_size * index * dtype.itemsize
                    spec = replace(spec, page_size_padded=size)
            case _:
                raise NotImplementedError("the plugin pages only full-history attention caches")
        if spec.page_size_bytes != page:
            raise ValueError(f"the engine pages {page} bytes a block, vLLM {spec.page_size_bytes}")
        specs |= {f"layers.{index}": spec for index in layers}
    return specs


def allocate(
    config: VllmConfig, decoder: Decoder, assigned: KVCacheConfig, states: int
) -> list[engine.decoder.Cache]:
    """The caches of `decoder` in the blocks vLLM `assigned`, once its groups hold the specs
    `describe` gave it, and in `states` entries of each recurrent one."""
    expected, caches = describe(config, decoder), paged(decoder.model.spec.cache)
    groups = assigned.kv_cache_groups
    # A request names its blocks cache by cache, as vLLM's block tables list its groups.
    if [set(group.layer_names) for group in groups] != [
        {f"layers.{index}" for index in cache.layers} for cache in caches
    ]:
        raise ValueError("vLLM's cache groups differ from the loaded model's")
    if assigned.num_blocks <= 0:
        raise ValueError("the scheduler must allocate at least one cache block")
    for group in groups:
        spec = group.kv_cache_spec
        layers = spec.kv_cache_specs if isinstance(spec, UniformTypeKVCacheSpecs) else {}
        if any(layers.get(name, spec) != expected[name] for name in group.layer_names):
            raise ValueError("vLLM's cache spec differs from the loaded model's")
    return hold(decoder, assigned.num_blocks, states)


def hold(decoder: Decoder, blocks: int, states: int) -> list[engine.decoder.Cache]:
    """The caches of `decoder`: `blocks` blocks of each paged one and `states` entries of each
    recurrent one."""
    return [
        engine.decoder.Cache(
            spec,
            decoder.device,
            states if isinstance(spec, engine.decoder.cache.Spec.Recurrent) else blocks,
        )
        for spec in decoder.model.spec.cache
    ]


def budget(device: engine.Device, utilization: float) -> int:
    """Bytes a chip of `device` has left for caches while the share of its memory past `utilization`
    stays free."""
    if not 0.0 <= utilization <= 1.0:
        raise ValueError(f"memory utilization must be in 0..1, not {utilization!r}")
    headroom = device.capacity - int(device.capacity * utilization)
    return max(0, device.available - headroom)


def block_bytes(caches: Sequence[engine.decoder.cache.Spec]) -> int:
    """Bytes per chip that one block of every paged cache of `caches` takes together."""
    return sum(spec.total_entry_bytes for spec in paged(caches))


def fit(caches: Sequence[engine.decoder.cache.Spec], memory: int, states: int) -> int:
    """Blocks each paged cache of `caches` may hold when they share `memory` bytes per chip with
    `states` entries of each recurrent one."""
    pages = paged(caches)
    kept = sum(spec.total_entry_bytes for spec in caches if spec not in pages)
    blocks = max(0, memory - states * kept) // block_bytes(caches)
    return min(blocks, *(spec.capacity for spec in pages))


@final
class States:
    """The entries of each recurrent cache, one of which each of `requests` holds as it runs. Entry
    0 holds no request: the engine pads its launches with it, as vLLM's null block does blocks."""

    def __init__(self, requests: int) -> None:
        self.count: int = requests + 1
        self._vacant: list[int] = list(range(1, self.count))
        self._held: dict[str, int] = {}

    def of(self, req_id: str) -> int:
        """The entry `req_id` holds, a vacant one at its first call."""
        if (state := self._held.get(req_id)) is None:
            state = self._held[req_id] = self._vacant.pop()
        return state

    def release(self, req_id: str) -> None:
        """Take back the entry of `req_id`, if it holds one."""
        if (state := self._held.pop(req_id, None)) is not None:
            self._vacant.append(state)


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


@final
class GatedDelta(Hybrid):
    """The same of a checkpoint that alternates gated-delta recurrence and attention."""

    @classmethod
    @override
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        text = vllm_config.model_config.hf_text_config
        config = GatedDeltaConfig.model_validate(text.to_dict())
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.linear_num_key_heads,
            config.linear_num_value_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
            config.linear_conv_kernel_dim,
        )

    @classmethod
    @override
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        # The platform pinned both cache dtypes to bfloat16 at startup.
        return torch.bfloat16, torch.bfloat16

    @classmethod
    @override
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()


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


class GatedDeltaConfig(BaseModel):
    """The fields of a gated-delta config that size its recurrent state."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
