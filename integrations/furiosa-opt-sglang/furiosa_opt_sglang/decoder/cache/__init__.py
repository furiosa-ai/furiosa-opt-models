"""The decoder caches as SGLang pools them.

- `Cache` holds the engine storage of the token pool's pages, `Allocator` hands out its slots, and
  `budget` is the memory left to size it by.
- The recurrent architectures' configurations declare the state layouts SGLang sizes its
  linear-attention pools by.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, ClassVar, Final, Protocol, Self, final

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
from furiosa_opt_models.cache_transfer import PageLayout

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention

    from furiosa_opt_sglang.decoder.cache.offload.transfer import _TransferOperation
    from furiosa_opt_sglang.decoder.inputs import Token
    from furiosa_opt_sglang.decoder.runner import Decoder


class _CacheTransferLifecycle(Protocol):
    """A remote transfer manager whose native copy bridge follows cache storage lifetime."""

    def attach_cache(self, cache: Cache) -> None: ...

    def release_cache(self, cache: Cache) -> None: ...


RELEASED: Final = (
    "the device memory this call reads is released: resume it, or reload the weights after a "
    "failed reload"
)


def paged_specs(
    specs: Sequence[engine.decoder.cache.Spec],
) -> tuple[engine.decoder.cache.Spec.Paged, ...]:
    """Parse the cache variants supported by the model's paged call path."""
    if not specs:
        raise NotImplementedError("the model's paged calls take only attention caches")
    selected: list[engine.decoder.cache.Spec.Paged] = []
    for spec in specs:
        if not isinstance(spec, engine.decoder.cache.Spec.Paged):
            raise NotImplementedError("the model's paged calls take only attention caches")
        selected.append(spec)
    return tuple(selected)


def paged_spec(specs: Sequence[engine.decoder.cache.Spec]) -> engine.decoder.cache.Spec.Paged:
    """SGLang's common token-slot view of the model's paged cache groups.

    Keep each native spec and window for model calls; this view only sizes the shared token pool.
    SGLang's snapshot interface supplies one page size and one K/V head layout for that pool.
    """
    selected = paged_specs(specs)
    first = selected[0]
    if any(
        (spec.block_size, spec.entry_bytes) != (first.block_size, first.entry_bytes)
        for spec in selected
    ):
        raise NotImplementedError(
            "SGLang's token pool needs one page size and K/V head layout across cache groups"
        )
    layers = sorted(layer for spec in selected for layer in spec.layers)
    if not layers:
        raise ValueError("model cache groups list no layer")
    if len(set(layers)) != len(layers):
        raise ValueError("model cache groups repeat a layer")
    for spec in selected:
        if (
            isinstance(
                spec.window,
                (engine.decoder.cache.Window.Sliding, engine.decoder.cache.Window.Chunked),
            )
            and spec.window.width <= 0
        ):
            raise ValueError("a cache window must be positive")
    return engine.decoder.cache.Spec.Paged(layers, first.block_size, first.entry_bytes)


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
    specs: tuple[engine.decoder.cache.Spec.Paged, ...] = ()

    @classmethod
    def parse(cls, decoder: Decoder, heads: int, width: int) -> Self:
        """Refuse a row format whose blocks the engine sizes otherwise."""
        dtype: torch.dtype = getattr(torch, decoder.model.spec.kv_cache)
        specs = paged_specs(decoder.model.spec.cache)
        spec = paged_spec(specs)
        size = spec.block_size * 2 * heads * width * dtype.itemsize
        if size != spec.block_bytes:
            raise ValueError(f"the engine pages {spec.block_bytes} bytes a block, SGLang {size}")
        return cls(spec, decoder.model.spec.chips, dtype, heads, width, specs)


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
        self._hicache_load_lock = Lock()
        self._latest_hicache_load_operation: _TransferOperation | None = None
        # SGLang's own `device` names the CPU its bookkeeping lies on.
        self.accelerator = device
        # None while released.
        self._storages: list[engine.decoder.Cache] = []
        self._layer_indices = {layer: index for index, layer in enumerate(pages.spec.layers)}
        self._layers: tuple[engine.Tensor[engine.device.Dram], ...] = ()
        self._transfer_manager: _CacheTransferLifecycle | None = None
        self.allocate()

    @property
    def head_num(self) -> int:
        """Return the local KV-head count expected by SGLang's disaggregation API."""
        return self.pages.heads

    def allocate(self) -> None:
        """Hold the token pool's pages, rounded up, and its dummy page on the device."""
        block = self.page_size
        blocks = (self.size + 2 * block - 1) // block
        specs = self.pages.specs or (self.pages.spec,)
        self._storages = [engine.decoder.Cache(spec, self.accelerator, blocks) for spec in specs]
        self._index_layers()
        if self._transfer_manager is not None:
            try:
                self._transfer_manager.attach_cache(self)
            except BaseException:
                self._storages = []
                self._index_layers()
                raise

    @property
    def storage(self) -> engine.decoder.Cache | None:
        """The first cache, for single-cache callers; model calls use all `storages`."""
        return self._storages[0] if self._storages else None

    @storage.setter
    def storage(self, value: engine.decoder.Cache | None) -> None:
        if value is None:
            if self._transfer_manager is not None:
                self._transfer_manager.release_cache(self)
            self._storages = []
        elif getattr(self, "_storages", []):
            primary = self._storages[0]
            if value.spec != primary.spec or value.count != primary.count:
                raise ValueError("replacement primary cache must preserve its spec and entry count")
            self._storages[0] = value
        else:
            specs = self.pages.specs or (self.pages.spec,)
            if len(specs) != 1:
                raise ValueError("restore all model caches with allocate(), not a primary cache")
            blocks = (self.size + 2 * self.page_size - 1) // self.page_size
            if value.spec != specs[0] or value.count != blocks:
                raise ValueError("replacement primary cache must preserve its spec and entry count")
            self._storages = [value]
        self._index_layers()
        if value is not None and self._transfer_manager is not None:
            self._transfer_manager.attach_cache(self)

    def bind_transfer_manager(self, manager: _CacheTransferLifecycle) -> None:
        """Keep the cache's local-copy bridge aligned with its allocated storage generation."""
        if self._transfer_manager is not None and self._transfer_manager is not manager:
            raise RuntimeError("a cache can have only one SGLang transfer manager")
        self._transfer_manager = manager

    @property
    def storages(self) -> tuple[engine.decoder.Cache, ...]:
        """Native caches in model spec order, sharing the token pool's block assignments."""
        return tuple(self._storages)

    def _index_layers(self) -> None:
        self._layers = tuple(
            storage
            for _, storage in sorted(
                (layer, storage)
                for cache in self._storages
                for layer, storage in zip(cache.spec.layers, cache.layers, strict=True)
            )
        )

    @property
    def layer_storage(self) -> tuple[engine.Tensor[engine.device.Dram], ...]:
        return self._layers

    def transfer_item_lens(self) -> list[int]:
        """Return SGLang's K-then-V item sizes for the engine's packed cache pages.

        Engine pages stay opaque on the device and are transferred through host staging, so this
        reports geometry without exposing cache addresses.
        """
        if not self._storages:
            raise RuntimeError("SGLang transfer geometry requires allocated engine cache storage")
        layout = PageLayout.of(self._storages, self.pages.chips)
        layer_sizes: dict[int, int] = {}
        for storage, ranges in zip(self._storages, layout.layer_ranges, strict=True):
            for layer, (_, size) in zip(storage.spec.layers, ranges, strict=True):
                if layer in layer_sizes:
                    raise ValueError("SGLang transfer cache layers must be unique and contiguous")
                layer_sizes[layer] = size
        layers = sorted(layer_sizes)
        if not layers or layers != list(range(len(layers))):
            raise ValueError("SGLang transfer cache layers must be unique and contiguous")
        sizes = [layer_sizes[layer] for layer in layers]
        if any(size % 2 for size in sizes):
            raise ValueError("engine KV pages cannot be split into logical K and V items")
        half_sizes = [size // 2 for size in sizes]
        return half_sizes + half_sizes

    def get_contiguous_buf_infos(self) -> tuple[list[int], list[int], list[int]]:
        """Describe cache geometry without exposing engine-owned device pages to SGLang.

        SGLang uses item sizes to shape transfer buffers; the adapter transfers the engine pages
        only through bounded host staging.
        """
        return [], [], self.transfer_item_lens()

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
            self, self._layer_indices[layer.layer_id], loc, torch.stack((cache_k, cache_v), dim=1)
        )

    def get_kv_size_bytes(self) -> tuple[int, int]:
        if self.storage is None:
            raise RuntimeError(RELEASED)
        half = sum(cache.bytes for cache in self.storages) // 2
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

    def register_hicache_load_operation(self, operation: _TransferOperation) -> None:
        """The newest FIFO load fences earlier copies when the decoder reads its cache."""
        with self._hicache_load_lock:
            self._latest_hicache_load_operation = operation

    def wait_for_hicache_load(self, consumer_index: int) -> None:
        """Wait for queued DMA and the native finish event before the decoder reads pages."""
        with self._hicache_load_lock:
            operation = self._latest_hicache_load_operation
        if operation is None:
            if consumer_index >= 0:
                raise RuntimeError(
                    "SGLang scheduled a HiCache load without a registered Furiosa transfer "
                    "operation"
                )
            return
        operation.synchronize()
        operation.finish_event.synchronize()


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
    storage = cache.layer_storage[layer]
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
