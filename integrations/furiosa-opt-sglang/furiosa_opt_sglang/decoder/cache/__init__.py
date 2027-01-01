"""The paged decoder cache as SGLang pools it: `Cache` holds the engine storage of the token pool's
pages, `Requests` the slots each request holds of it and `Allocator` hands them out; `budget` is the
memory left to size it by. `recurrent` declares the state of the architectures that keep one."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Self, final

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator, paged
from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
from typing_extensions import override

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sglang.srt.layers.radix_attention import RadixAttention

    from furiosa_opt_sglang.decoder.inputs import Token
    from furiosa_opt_sglang.decoder.model import Decoder

RELEASED: Final = (
    "the device memory this call reads is released: resume it, or reload the weights after a "
    "failed reload"
)


@final
class Cache(KVCache):
    """Keep engine storage alive for the runner, independently of request eviction; SGLang's memory
    saver drops the storage and allocates it again."""

    def __init__(
        self,
        device: engine.Device,
        pages: Pages,
        size: int,
        recurrent: Sequence[engine.decoder.cache.Spec.Recurrent] = (),
        states: int = 0,
    ) -> None:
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
        # The recurrent caches beside the pages, of `states` entries each.
        self.recurrent = recurrent
        self.states = states
        # None while released.
        self.storage: engine.decoder.Cache | None = None
        self.recurrent_storage: list[engine.decoder.Cache] = []
        self.allocate()

    def allocate(self) -> None:
        """Hold the token pool's pages, rounded up, its dummy page and the recurrent entries on the
        device."""
        block = self.page_size
        blocks = (self.size + 2 * block - 1) // block
        self.storage = engine.decoder.Cache(self.pages.spec, self.accelerator, blocks)
        self.recurrent_storage = [
            engine.decoder.Cache(spec, self.accelerator, self.states) for spec in self.recurrent
        ]

    def release(self) -> None:
        """Drop the storage of every cache."""
        self.storage = None
        self.recurrent_storage = []

    @property
    def held(self) -> list[engine.decoder.Cache]:
        """The storage of each cache in the decoder's order, which a released pool refuses."""
        if self.storage is None:
            raise RuntimeError(RELEASED)
        return [self.storage, *self.recurrent_storage]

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
        self._write(layer.layer_id - self.start_layer, loc, torch.stack((cache_k, cache_v), dim=1))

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
        return [[list(self._read(layer, indices).unbind(dim=1))] for layer in range(self.layer_num)]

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
            self._write(layer, indices, torch.cat([torch.stack(pair, dim=1) for pair in chunks]))

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        # A verified chain's accepted rows already sit in the slots they commit to.
        if torch.equal(tgt_loc, src_loc):
            return
        self.load_cpu_copy(self.get_cpu_copy(src_loc), tgt_loc)

    @property
    def _shape(self) -> tuple[int, int, int]:
        """A token's row: its keys, then its values, of every head."""
        return 2, self.pages.heads, self.pages.width

    def _read(self, layer: int, indices: torch.Tensor) -> torch.Tensor:
        """The `layer` rows of the token slots `indices`, on the host."""
        if indices.numel() == 0:
            return torch.empty((0, *self._shape), dtype=self.dtype)
        _, blocks, rows = self._blocks(layer, indices)
        return blocks[rows].contiguous().view(self.dtype).reshape(-1, *self._shape)

    def _write(self, layer: int, indices: torch.Tensor, values: torch.Tensor) -> None:
        """Replace the `layer` rows of the token slots `indices` by `values`."""
        if indices.numel() == 0:
            return
        if values.dtype != self.dtype or values.shape != (indices.numel(), *self._shape):
            raise ValueError("snapshot shape or dtype differs from the cache")
        windows, blocks, rows = self._blocks(layer, indices)
        blocks[rows] = values.contiguous().view(torch.uint8).reshape(indices.numel(), -1)
        for window, block in zip(windows, blocks, strict=True):
            _ = self.accelerator.to_device([(engine.Tensor.from_dlpack(block), window)])

    def _blocks(
        self, layer: int, indices: torch.Tensor
    ) -> tuple[
        list[engine.Tensor[engine.device.Dram]], torch.Tensor, tuple[torch.Tensor, torch.Tensor]
    ]:
        """The `layer` blocks that hold the token slots `indices`: each on the device, their bytes a
        token's row on the host, and where among those each slot's row lies."""
        if self.pages.index:
            # The storage holds every page's keys, then every page's values, so no window is a page.
            raise NotImplementedError("indexed attention pages do not move to host memory")
        if self.storage is None:
            raise RuntimeError(RELEASED)
        blocks, inverse = torch.unique(indices // self.page_size, return_inverse=True)
        storage = self.storage.layers[layer]
        windows = [storage[block : block + 1] for block in blocks.tolist()]
        parts: list[torch.Tensor] = []
        # The batched copies refuse a cache on several chips, whose first chip alone is no snapshot.
        for window in windows:
            host = engine.Tensor.empty(window.shape, "uint8")
            self.accelerator.to_host([(window, host)]).wait()
            parts.append(torch.from_dlpack(host))
        size = math.prod(self._shape) * self.dtype.itemsize
        rows = torch.cat(parts).reshape(-1, self.page_size, size)
        return windows, rows, (inverse, indices % self.page_size)


@dataclass(frozen=True, slots=True)
class Pages:
    """A decoder's paged keys and values as the token pool keeps them: the blocks of `spec`, a part
    of each block on every one of `chips` chips, where a token's row holds `heads` keys, then as
    many values, of `width` elements of `dtype` each, which the engine does not report. Indexed
    attention also keeps an `index` key of that many elements for each token."""

    spec: engine.decoder.cache.Spec.Paged
    chips: int
    dtype: torch.dtype
    heads: int
    width: int
    index: int = 0

    @classmethod
    def parse(cls, decoder: Decoder, heads: int, width: int, index: int = 0) -> Self:
        """Refuse a row format whose blocks the engine sizes otherwise."""
        dtype: torch.dtype = getattr(torch, decoder.model.spec.kv_cache)
        spec = decoder.cache
        size = spec.block_size * (2 * heads * width + index) * dtype.itemsize
        if size != spec.block_bytes:
            raise ValueError(f"the engine pages {spec.block_bytes} bytes a block, SGLang {size}")
        return cls(spec, decoder.model.spec.chips, dtype, heads, width, index)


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

    @staticmethod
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
            slots = out_cache_loc[offset : offset + end - start]
            req_to_token[req_pool_indices[i], start:end] = slots
            offset += end - start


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


def budget(device: engine.Device, utilization: float) -> int:
    """Bytes a chip of `device` has left for caches while the share of its memory past `utilization`
    stays free."""
    if not 0.0 <= utilization <= 1.0:
        raise ValueError(f"memory utilization must be in 0..1, not {utilization!r}")
    headroom = device.capacity - int(device.capacity * utilization)
    return max(0, device.available - headroom)
