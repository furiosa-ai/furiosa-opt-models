# pyright: reportImportCycles=false
"""The caches of a decoder as vLLM pages them: the config vLLM keeps of each group of blocks, the
entries each request's calls name, the memory the caches may take and the blocks that fit it, and
the recurrent state layout of a hybrid checkpoint."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Final, NoReturn, TypeAlias, final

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
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    MambaSpec,
    ManagerConfig,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

import furiosa_opt_models as engine
from furiosa_opt_vllm.bindings import HybridType
from furiosa_opt_vllm.decoder.cache.manager import window_config

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFunc
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from furiosa_opt_vllm.decoder.inputs import CachedRequestState
    from furiosa_opt_vllm.decoder.model import Decoder

    Spec: TypeAlias = engine.decoder.cache.Spec
    Table: TypeAlias = engine.decoder.cache.Table


# The layouts in which each layer's blocks fill one contiguous range, as a layer's view reads them.
LAYOUTS: Final = tuple(
    layout.name for layout in KVCacheLayout if layout.is_layer_compact and layout.is_block_compact
)


@dataclass(frozen=True, slots=True)
class Layout:
    """The vLLM groups that page a decoder's caches, one item a cache.

    - `groups`: the group whose table lists the cache's entries; none where the runner assigns them
      or where the roles of a partitioned cache page apart.
    - `recurrent`: whether the entries are recurrent states.
    - `roles`: the group of each role of a partitioned cache, none for another cache.
    """

    groups: tuple[int | None, ...] = ()
    recurrent: tuple[bool, ...] = ()
    roles: tuple[tuple[int, ...] | None, ...] = ()
    # The positions a block of a recurrent table spans.
    span: int = 1


def width(reach: engine.decoder.cache.Window) -> int | None:
    """The last positions a row may read, none for all of them. A chunked window reads no more of
    them than a sliding one of its width."""
    match reach:
        case engine.decoder.cache.Window.Full():
            return None
        case engine.decoder.cache.Window.Sliding(positions) | engine.decoder.cache.Window.Chunked(
            positions
        ):
            return positions
        case _:
            raise NotImplementedError(f"the plugin pages no cache of window {reach}")


def role_names(index: int, roles: Sequence[engine.decoder.cache.Role]) -> list[str]:
    """The vLLM layer that pages each role of partitioned cache `index`: roles of one block size,
    window and half-page class share one."""
    first: dict[tuple[int, int | None, bool, bool], str] = {}
    found: list[str] = []
    for at, role in enumerate(roles):
        chunked = isinstance(role.window, engine.decoder.cache.Window.Chunked)
        key = role.block_size, width(role.window), chunked, role.halves
        found.append(first.setdefault(key, f"caches.{index}.{at}"))
    return found


def names(caches: Sequence[Spec], *, caching: bool) -> list[str | None]:
    """The vLLM layer that pages each of `caches`: none for a partitioned cache, whose roles page
    apart, and none for recurrent states without prefix `caching`, which vLLM does not page."""
    first: dict[tuple[int, int | None] | None, str] = {}
    found: list[str | None] = []
    for index, cache in enumerate(caches):
        match cache:
            case engine.decoder.cache.Spec.Paged(block_size=size, window=reach):
                key = size, width(reach)
            case engine.decoder.cache.Spec.Recurrent() if caching:
                key = None
            case _:
                found.append(None)
                continue
        found.append(first.setdefault(key, f"caches.{index}"))
    return found


def manage(role: engine.decoder.cache.Role | Spec.Paged) -> ManagerConfig:
    """vLLM's manager of the blocks of `role`, or of a paged cache, under its window."""
    positions = width(role.window)
    if positions is None:
        return ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
    # A block of a role that holds one whole chunk is read by its own positions alone.
    aligned = (
        isinstance(role, engine.decoder.cache.Role)
        and isinstance(role.window, engine.decoder.cache.Window.Chunked)
        and positions == role.block_size
    )
    return window_config(positions, aligned=aligned)


def describe(config: VllmConfig, decoder: Decoder) -> dict[str, KVCacheLayerConfig]:
    """vLLM's config of each group of blocks `decoder` pages, under the name `names` or
    `role_names` gives it."""
    model, settings, limits = config.model_config, config.cache_config, decoder.model.spec
    paged: dict[str, list[Spec]] = {}
    roles: dict[str, engine.decoder.cache.Role] = {}
    pages: list[int] = []
    pagers = names(limits.cache, caching=settings.enable_prefix_caching)
    for index, (cache, name) in enumerate(zip(limits.cache, pagers, strict=True)):
        if isinstance(cache, engine.decoder.cache.Spec.Partitioned):
            pages.append(cache.total_entry_bytes)
            roles = dict(zip(role_names(index, cache.roles), cache.roles, strict=True)) | roles
        elif name is not None:
            paged.setdefault(name, []).append(cache)
    # vLLM's pool holds pages of one size, which a smaller one pads.
    page = max([*map(block_bytes, paged.values()), *pages], default=0)
    dtype: torch.dtype = getattr(torch, limits.kv_cache)
    configs: dict[str, KVCacheLayerConfig] = {}
    for name, held in paged.items():
        if isinstance(first := held[0], engine.decoder.cache.Spec.Paged):
            spec: KVCacheSpec = AttentionSpec(
                block_size=first.block_size,
                num_kv_heads=model.get_num_kv_heads(config.parallel_config),
                head_size=model.get_head_size(),
                dtype=dtype,
                page_size_padded=page,
            )
            for cache in held:
                if (size := cache.entry_bytes) != spec.real_page_size_bytes:
                    raise ValueError(
                        f"the engine pages {size} bytes a block, vLLM {spec.real_page_size_bytes}"
                    )
            manager = manage(first)
        else:
            spec = MambaSpec(
                block_size=settings.mamba_block_size or settings.block_size,
                shapes=((block_bytes(held),),),
                dtypes=(torch.uint8,),
                page_size_padded=page,
            )
            manager = ManagerConfig(MambaManager, MambaManager.Params(enable_prefix_caching=True))
        configs[name] = KVCacheLayerConfig(manager_config=manager, spec=spec)
    for name, role in roles.items():
        # The engine sizes a role's records itself, so vLLM counts its pages alone.
        spec = AttentionSpec(
            block_size=role.block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=dtype,
            page_size_padded=page,
        )
        configs[name] = KVCacheLayerConfig(manager_config=manage(role), spec=spec)
    return configs


def allocate(
    config: VllmConfig, decoder: Decoder, assigned: KVCacheConfig
) -> tuple[list[engine.decoder.Cache], Layout]:
    """The caches of `decoder` in the blocks vLLM `assigned`, once its groups hold the configs
    `describe` gave it, and the groups that page each."""
    expected, caches = describe(config, decoder), decoder.model.spec.cache
    groups = assigned.kv_cache_groups
    tables = {name: index for index, group in enumerate(groups) for name in group.layer_names}
    if tables.keys() != expected.keys() or len(groups) != len(tables):
        raise ValueError("vLLM's cache groups differ from the loaded model's")
    if assigned.num_blocks <= 0:
        raise ValueError("the scheduler must allocate at least one cache block")
    if any(
        group.kv_cache_specs[name] != expected[name].spec
        or group.manager_config != expected[name].manager_config
        for group in groups
        for name in group.layer_names
    ):
        raise ValueError("vLLM's cache spec differs from the loaded model's")
    settings, seats = config.cache_config, config.scheduler_config.max_num_seqs
    pagers = names(caches, caching=settings.enable_prefix_caching)
    layout = Layout(
        tuple(None if name is None else tables[name] for name in pagers),
        tuple(isinstance(cache, engine.decoder.cache.Spec.Recurrent) for cache in caches),
        tuple(
            tuple(tables[name] for name in role_names(index, cache.roles))
            if isinstance(cache, engine.decoder.cache.Spec.Partitioned)
            else None
            for index, cache in enumerate(caches)
        ),
        settings.mamba_block_size or settings.block_size,
    )

    def count(cache: Spec, name: str | None) -> int:
        if isinstance(cache, engine.decoder.cache.Spec.Partitioned):
            return cache.pages
        return seats if name is None else assigned.num_blocks

    return [
        engine.decoder.Cache(cache, decoder.device, count(cache, name))
        for cache, name in zip(caches, pagers, strict=True)
    ], layout


@dataclass(slots=True)
class Entries:
    """The entries of each cache that every live request's calls name."""

    layout: Layout = field(default_factory=Layout)
    # The requests a batch holds at most, one state each where vLLM pages none.
    seats: int = 0
    # A request's blocks as the engine's calls name them, listed once and extended as vLLM's grow.
    tables: dict[str, list[Table]] = field(default_factory=dict)
    # The entry a request's last call wrote its recurrent state to.
    states: dict[str, int] = field(default_factory=dict)
    # The entry the runner assigns a request's recurrent state where vLLM pages none.
    slots: dict[str, int] = field(default_factory=dict)

    def retire(self, req_id: str) -> None:
        """Forget `req_id`, whose blocks vLLM freed or replaced, and with them its states."""
        for held in (self.tables, self.states, self.slots):
            _ = held.pop(req_id, None)

    def grow(self, request: CachedRequestState, added: Sequence[Sequence[int]]) -> None:
        """Follow `request`'s block table past the blocks `added` to each vLLM group."""
        if (tables := self.tables.get(request.req_id)) is None:
            return
        for index, (group, roles) in enumerate(
            zip(self.layout.groups, self.layout.roles, strict=True)
        ):
            if roles is not None:
                if any(delta := [added[role] for role in roles]):
                    tables[index].append(delta)
            elif group is not None and added[group] and not self.layout.recurrent[index]:
                tables[index] = engine.decoder.cache.Table.Paged(request.block_ids[group])

    def named(self, request: CachedRequestState, start: int, end: int) -> list[Table]:
        """The entries of each cache that a call of `request`'s rows from `start` on names, in a
        step that ends at `end`: every block of a paged or partitioned one, and the states a
        recurrent one reads and writes, the call writing the entry of its end."""
        layout, req_id = self.layout, request.req_id
        if (tables := self.tables.get(req_id)) is None:
            blocks = request.block_ids
            tables = self.tables[req_id] = [
                engine.decoder.cache.Table.partitioned([blocks[role] for role in roles])
                if roles is not None
                else engine.decoder.cache.Table.Paged(
                    [] if state or group is None else blocks[group]
                )
                for group, state, roles in zip(
                    layout.groups, layout.recurrent, layout.roles, strict=True
                )
            ]
        if True not in layout.recurrent:
            return tables
        read = self.states.get(req_id)
        if read is None and start > 0:
            read = self.entry(request, start)
        written = self.states[req_id] = self.entry(request, end)
        states = engine.decoder.cache.Table.Recurrent([written], read=read)
        return [
            states if state else table
            for table, state in zip(tables, layout.recurrent, strict=True)
        ]

    def entry(self, request: CachedRequestState, end: int) -> int:
        """The entry that holds `request`'s recurrent state after its first `end` positions."""
        layout = self.layout
        group = layout.groups[layout.recurrent.index(True)]
        if group is not None:
            return request.block_ids[group][(end - 1) // layout.span]
        if (slot := self.slots.get(request.req_id)) is None:
            taken = set(self.slots.values())
            slot = next(at for at in range(self.seats) if at not in taken)
            self.slots[request.req_id] = slot
        return slot


def copy_states(
    caches: Sequence[engine.decoder.Cache],
    layout: Layout,
    device: engine.Device,
    copies: Sequence[KVCacheBlockCopy],
) -> None:
    """Copy the recurrent states of the blocks vLLM shares until a request writes them."""
    pairs = [
        (
            layer[item.src_block_id : item.src_block_id + 1],
            layer[item.dst_block_id : item.dst_block_id + 1],
        )
        for cache, recurrent in zip(caches, layout.recurrent, strict=True)
        if recurrent
        for item in copies
        for layer in cache.layers
    ]
    if pairs:
        _ = device.copy(pairs)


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
        del vllm_config
        # The platform pinned both cache dtypes to float32 at startup.
        return torch.float32, torch.float32

    @classmethod
    @override
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.mamba2_state_copy_func()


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
