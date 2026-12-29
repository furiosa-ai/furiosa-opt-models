"""The decoder caches as SGLang pools them.

- `Cache` holds the engine storage of the token pool's pages, `Allocator` hands out its slots, and
  `budget` is the memory left to size it by.
- The recurrent architectures' configurations declare the state layouts SGLang sizes its
  linear-attention pools by.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, Self, final

import torch
from sglang.srt.configs.mamba_utils import (
    BaseLinearStateParams,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator, paged
from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
from transformers import BambaConfig as TransformersBambaConfig
from transformers import Mamba2Config as TransformersMamba2Config
from transformers import MambaConfig as TransformersMambaConfig
from typing_extensions import override

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention

    from furiosa_opt_sglang.decoder.inputs import Token
    from furiosa_opt_sglang.decoder.runner import Decoder

RELEASED: Final = (
    "the device memory this call reads is released: resume it, or reload the weights after a "
    "failed reload"
)


@dataclass(frozen=True, slots=True)
class Pages:
    """A decoder's paged keys and values as the token pool keeps them: the blocks of `spec`, a part
    of each block on every one of `chips` chips, where a token's row holds `heads` keys, then as
    many values, of `width` elements of `dtype` each, which the engine does not report."""

    spec: engine.decoder.cache.Spec.Paged
    chips: int
    dtype: torch.dtype
    heads: int
    width: int

    @classmethod
    def parse(cls, decoder: Decoder, heads: int, width: int) -> Self:
        """Refuse a row format whose blocks the engine sizes otherwise."""
        dtype: torch.dtype = getattr(torch, decoder.model.spec.kv_cache)
        spec = decoder.cache
        size = spec.block_size * 2 * heads * width * dtype.itemsize
        if size != spec.block_bytes:
            raise ValueError(f"the engine pages {spec.block_bytes} bytes a block, SGLang {size}")
        return cls(spec, decoder.model.spec.chips, dtype, heads, width)


@final
class Cache(KVCache):
    """Keep engine storage alive for the runner, independently of request eviction; SGLang's memory
    saver drops the storage and allocates it again."""

    def __init__(self, device: engine.Device, pages: Pages, size: int) -> None:
        block, layers = pages.spec.block_size, pages.spec.layers
        super().__init__(
            size,
            block,
            pages.dtype,
            len(layers),
            "cpu",
            enable_memory_saver=False,
            start_layer=layers[0],
            end_layer=layers[-1],
        )
        self.pages = pages
        # SGLang's own `device` names the CPU its bookkeeping lies on.
        self.accelerator = device
        # None while released.
        self.storage: engine.decoder.Cache | None = None
        self.allocate()

    def allocate(self) -> None:
        """Hold the token pool's pages, rounded up, and its dummy page on the device."""
        block = self.page_size
        blocks = (self.size + 2 * block - 1) // block
        self.storage = engine.decoder.Cache(self.pages.spec, self.accelerator, blocks)

    @override
    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("NPU storage requires get_cpu_copy for a host snapshot")

    @override
    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.get_kv_buffer(layer_id)[0]

    @override
    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.get_kv_buffer(layer_id)[1]

    @override
    def set_kv_buffer(
        self, layer: RadixAttention, loc: torch.Tensor, cache_k: torch.Tensor, cache_v: torch.Tensor
    ) -> None:
        _ = copy(
            self, layer.layer_id - self.start_layer, loc, torch.stack((cache_k, cache_v), dim=1)
        )

    def get_kv_size_bytes(self) -> tuple[int, int]:
        if self.storage is None:
            raise RuntimeError(RELEASED)
        half = self.storage.bytes // 2
        return half, half

    @override
    def get_cpu_copy(
        self,
        indices: torch.Tensor,
        mamba_indices: torch.Tensor | None = None,
        req_pool_index: torch.Tensor | None = None,
    ) -> list[list[list[torch.Tensor]]]:
        if mamba_indices is not None:
            raise ValueError("this cache contains attention state only")
        return [[list(copy(self, layer, indices).unbind(dim=1))] for layer in range(self.layer_num)]

    @override
    def load_cpu_copy(
        self,
        kv_cache_cpu: list[list[list[torch.Tensor]]],
        indices: torch.Tensor,
        mamba_indices: torch.Tensor | None = None,
        req_pool_index: torch.Tensor | None = None,
    ) -> None:
        if mamba_indices is not None:
            raise ValueError("this cache contains attention state only")
        for layer, chunks in enumerate(kv_cache_cpu):
            _ = copy(self, layer, indices, torch.cat([torch.stack(pair, dim=1) for pair in chunks]))

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        # A verified chain's accepted rows already sit in the slots they commit to.
        if torch.equal(tgt_loc, src_loc):
            return
        self.load_cpu_copy(self.get_cpu_copy(src_loc), tgt_loc)


@final
class Requests(ReqToTokenPool):
    """SGLang's request rows; releasing a row drops the token a greedy step left for its next step.

    A released row's request runs no further step from that row, so its token has no reader."""

    def __init__(self, size: int, context: int, selected: dict[int, Token]) -> None:
        super().__init__(size, context, "cpu", enable_memory_saver=False)
        self.selected = selected

    @override
    def free_rows(self, indices: list[int]) -> None:
        for index in indices:
            _ = self.selected.pop(index, None)
        super().free_rows(indices)

    @override
    def clear(self) -> None:
        self.selected.clear()
        super().clear()


@final
class Allocator(PagedTokenToKVPoolAllocator):
    """Use SGLang's block allocator with its CPU reference index function."""

    @override
    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int | None = None,
    ) -> torch.Tensor | None:
        counts = (seq_lens_cpu + self.page_size - 1) // self.page_size - (
            prefix_lens_cpu + self.page_size - 1
        ) // self.page_size
        needed = int(counts.sum())
        if needed > len(self.free_pages):
            return None
        output = torch.empty(extend_num_tokens, dtype=torch.int64, device="cpu")
        paged.alloc_extend_naive(
            prefix_lens, seq_lens, last_loc, self.free_pages, output, self.page_size, "cpu"
        )
        self.free_pages = self.free_pages[needed:]
        return output

    @override
    def alloc_decode(
        self, seq_lens: torch.Tensor, seq_lens_cpu: torch.Tensor, last_loc: torch.Tensor
    ) -> torch.Tensor | None:
        return self.alloc_extend(
            seq_lens - 1, seq_lens_cpu - 1, seq_lens, seq_lens_cpu, last_loc, len(seq_lens)
        )


@final
class Attention(AttentionBackend):
    """Expose scheduler defaults; the engine model executes attention."""


def copy(
    cache: Cache, layer: int, indices: torch.Tensor, values: torch.Tensor | None = None
) -> torch.Tensor:
    """The `layer` rows at `indices` on the host, after writing `values` there when given."""
    pages, page, dtype = cache.pages, cache.page_size, cache.dtype
    shape = (2, pages.heads, pages.width)
    if indices.numel() == 0:
        return torch.empty((0, *shape), dtype=dtype)
    blocks, inverse = torch.unique(indices // page, return_inverse=True)
    if cache.storage is None:
        raise RuntimeError(RELEASED)
    storage = cache.storage.layers[layer]
    windows = [storage[block : block + 1] for block in blocks.tolist()]

    # The batched copies refuse a cache on several chips, whose first chip alone is no snapshot.
    def read(window: engine.Tensor[engine.device.Dram]) -> torch.Tensor:
        host = engine.Tensor.empty(window.shape, "uint8")
        cache.accelerator.to_host([(window, host)]).wait()
        return torch.from_dlpack(host)

    data = torch.cat([read(window) for window in windows])
    data = data.reshape(-1, page, 2 * pages.heads * pages.width * dtype.itemsize)
    offsets = indices % page
    if values is not None:
        if values.dtype != dtype or values.shape != (indices.numel(), *shape):
            raise ValueError("snapshot shape or dtype differs from the cache")
        data[inverse, offsets] = values.contiguous().view(torch.uint8).reshape(indices.numel(), -1)
        for window, value in zip(windows, data, strict=True):
            _ = cache.accelerator.to_device([(engine.Tensor.from_dlpack(value), window)])
    return data[inverse, offsets].contiguous().view(dtype).reshape(-1, *shape)


def assign(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
    batch_size: int,
) -> None:
    """Write each request's new cache slots into its row of the request table."""
    offset = 0
    for i in range(batch_size):
        start, end = int(start_offset[i]), int(end_offset[i])
        req_to_token[req_pool_indices[i], start:end] = out_cache_loc[offset : offset + end - start]
        offset += end - start


def budget(device: engine.Device, utilization: float) -> int:
    """Bytes a chip of `device` has left for caches while the share of its memory past `utilization`
    stays free."""
    if not 0.0 <= utilization <= 1.0:
        raise ValueError(f"memory utilization must be in 0..1, not {utilization!r}")
    headroom = device.capacity - int(device.capacity * utilization)
    return max(0, device.available - headroom)


# The dtype of every recurrent state the engine keeps.
STATE: Final = Mamba2StateDType(conv=torch.float32, temporal=torch.float32)


@dataclass(kw_only=True, frozen=True)
class StateShape:
    conv: list[tuple[int, int]]
    temporal: tuple[int, int]


@dataclass(kw_only=True, frozen=True)
class StateParameters(BaseLinearStateParams):
    shape: StateShape


class Attentionless:
    """The attention SGLang reads of a configuration none of whose layers attend."""

    # SGLang reads attention dimensions even when the attention layer list is empty.
    num_attention_heads: ClassVar[int] = 1
    num_key_value_heads: ClassVar[int] = 1

    @property
    def full_attention_layer_ids(self) -> list[int]:
        return []


@final
class MambaConfig(Attentionless, TransformersMambaConfig):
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
class Mamba2Config(Attentionless, TransformersMamba2Config):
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
class BambaConfig(TransformersBambaConfig):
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
