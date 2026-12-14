"""The cache the plugin reports to vLLM and allocates on the engine: vLLM pages each paged group,
and the engine keeps each state group's state a sequence beside the pages.

- vLLM pages the paged groups of one block size and window as one layer, named by
  `layer_names`, whose page holds a page of every layer of those groups, padded to the largest
  such page: vLLM's hybrid allocator gives every layer pages of one size and splits the layers of
  one spec into groups of the fewest layers a spec holds, so one layer a block table keeps the
  engine's groups whole, and the groups of one block of positions take one block of vLLM's.
- vLLM names a block in one group's table at a time, so the engine's groups of different tables
  share storage: a block holds the pages of the table that names it, and costs the most any table
  holds of a page size rather than every group's page.
- A request takes, for each paged group, the block table of the vLLM group that holds its layer,
  and for each state group the state block the runner keys to the request. The engine's cache
  keeps each request's block IDs between calls under a number of its own (`Sequences`): a
  request's first call names every one, a later call only those its tables took since, and a
  request that ended is forgotten, so its number never names another request's blocks.
- For a hybrid model vLLM also pages each state group as one Mamba layer, whose blocks hold
  snapshots of a sequence's state where a cached prefix ends, and a vLLM block of a paged group
  spans as many engine blocks as cover the largest state page. A step that ends such a block
  saves each of its requests' state into its blocks there, and a request vLLM admits after a
  cached prefix restores its state from the blocks where the prefix ends.
- Fixed lanes whose units pack one table's blocks hold each chip's run in two classes: its first
  blocks a page each, for every other table, then the packed table's blocks in units. `SPLIT`
  divides the run's pages between them, and vLLM's one pool of uniform pages counts both.
"""

from __future__ import annotations

import inspect
import itertools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, assert_never, cast, final

import torch
from vllm.logger import logger
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    MambaSpec,
    ManagerConfig,
)

import furiosa_opt_engine as engine
from furiosa_opt_vllm import mirror, spread, window
from furiosa_opt_vllm.cache import assigned
from furiosa_opt_vllm.decoder import RELEASED, Decoder
from furiosa_opt_vllm.multimodal import Media

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from furiosa_opt_vllm.runner import Runner

# vLLM's hybrid allocator names a block in one KV cache group's table at a time, a group for each
# block size and window of the paged groups (`layer_names`).
TABLES: Final = getattr(getattr(engine.decoder, "BlockTables", None), "EACH", None)

# The `additional_config` key of the share of a chip's pages of fixed lanes whose blocks are pages,
# of lanes whose units pack a table's blocks: 1 packs none. By default, the share a session's
# blocks of the other tables take at 500 users.
SPLIT = "furiosa_split"
SHARE: Final = 0.3


def layer_names(cache: engine.decoder.CacheSpec) -> list[list[str]]:
    """The names vLLM pages each group under: `groups.{index}` of the first paged group of its
    block size and window, or of the group itself for one of another kind."""
    first: dict[tuple[int, int | None], int] = {}
    return [
        [
            f"groups.{first.setdefault((cache.pools[group.pool].block, group.window), at)}"
            if is_paged(group)
            else f"groups.{at}"
        ]
        for at, group in enumerate(cache.groups)
    ]


def layer_bytes(cache: engine.decoder.CacheSpec) -> dict[str, int]:
    """Bytes of a block of each layer vLLM pages, by name: a page of every layer of its groups."""
    held: dict[str, int] = {}
    for group, [name] in zip(cache.groups, layer_names(cache), strict=True):
        held[name] = held.get(name, 0) + group_bytes(cache, group)
    return held


def sequences(runner: Runner, cache: engine.decoder.CacheSpec) -> int:
    """Sequences the engine keeps the state of at once: the spec's for a spec of a state group,
    whose slots its decoder fixes, else every sequence vLLM runs at once."""
    if any(isinstance(group.kind, engine.decoder.Kind.State) for group in cache.groups):
        return cache.sequences
    return runner.vllm_config.scheduler_config.max_num_seqs


def state_bytes(cache: engine.decoder.CacheSpec, count: int) -> int:
    """Bytes a chip holds of the state groups of `count` sequences: a page of every layer for the
    zero state and each sequence."""
    return sum(
        (count + 1) * group_bytes(cache, group)
        for group in cache.groups
        if isinstance(group.kind, engine.decoder.Kind.State)
    )


@dataclass(frozen=True, slots=True)
class Pages:
    """How vLLM's blocks page a cache: the engine blocks one vLLM block of a paged group spans,
    whether vLLM pages the state groups' snapshots, and the bytes one vLLM block of every group
    spans, each group's padded to the largest."""

    span: int
    snapshots: bool
    page: int

    @classmethod
    def of(cls, cache: engine.decoder.CacheSpec, runner: Runner) -> Pages:
        """The pages of `cache` under the runner's config: a hybrid model's state groups page as
        vLLM's Mamba layers, and its vLLM block, which vLLM aligned to cover a state page, spans
        that many tokens of the paged groups' one block size."""
        hybrid = runner.vllm_config.model_config.is_hybrid
        paged = [group for group in cache.groups if is_paged(group)]
        tokens = {cache.pools[group.pool].block for group in paged}
        block = runner.vllm_config.cache_config.block_size
        match hybrid, sorted(tokens):
            case False, _:
                span = 1
            case True, [engine_block] if block % engine_block == 0:
                span = block // engine_block
            case True, _:
                raise ValueError(
                    f"the engine pages blocks of {sorted(tokens)} tokens, vLLM of {block}"
                )
        held = layer_bytes(cache)
        layers = [
            held[name] * (span if is_paged(group) else 1)
            for group, [name] in zip(cache.groups, layer_names(cache), strict=True)
            if is_paged(group) or hybrid
        ]
        return cls(span, hybrid, max(layers, default=0))

    def bytes(self, cache: engine.decoder.CacheSpec, snapshots: bool, chips: int) -> float:
        """Bytes a chip holds for one vLLM block: the paged groups' pages for each engine block it
        spans, each vLLM table's groups sharing storage with the other tables' (`TABLES`), and,
        when vLLM caches prefixes, a page of each state group's layers for its snapshot; of a cache
        that keeps each block on one of `chips` chips, a share of them."""
        share = chips if cache.copies == engine.decoder.Copies.ONE else 1
        paged, _ = cache.block_bytes(TABLES)
        states = sum(
            group_bytes(cache, group)
            for group in cache.groups
            if isinstance(group.kind, engine.decoder.Kind.State)
        )
        return (paged * self.span + states * int(snapshots)) / share


def dynamic(runner: Runner, cache: engine.decoder.CacheSpec) -> bool:
    """Whether fixed lanes dynamically share physical pages across unpacked and packed blocks."""
    additional = cast("dict[str, object]", runner.vllm_config.additional_config)
    if cache.units is None or SPLIT in additional:
        return False
    try:
        return "dynamic" in inspect.signature(engine.decoder.Cache).parameters
    except (TypeError, ValueError):
        return False


def runs(runner: Runner, cache: engine.decoder.CacheSpec) -> tuple[int, int]:
    """The blocks a chip's run of fixed lanes holds and the last of them its units pack: dynamic
    overlapping units by default, or a static `SPLIT` partition when explicitly configured."""
    extent = cache.capacity(TABLES, 1)
    if dynamic(runner, cache):
        assert cache.units is not None
        pages, slots, _ = cache.units
        packed_blocks = (max(0, extent - 1) // pages) * slots
        return extent + packed_blocks, packed_blocks
    share = float(
        cast("dict[str, object]", runner.vllm_config.additional_config).get(SPLIT, SHARE)  # pyright: ignore[reportArgumentType]
    )
    if not 0 < share <= 1:
        raise ValueError(f"{SPLIT} gives the paged blocks a share of the pages in (0, 1]")
    if cache.units is None or share == 1:
        return extent, 0
    pages, slots, _ = cache.units
    paged = max(2, round(share * extent))
    packed_blocks = (extent - paged) // pages * slots
    return paged + packed_blocks, packed_blocks


def packed(runner: Runner, cache: engine.decoder.CacheSpec, run: int) -> int:
    """The last blocks of a chip's run of `run` blocks that the units of `cache`'s fixed lanes
    hold, dynamically overlapping `1..=E` or in the static share `runs` gives them."""
    if dynamic(runner, cache):
        assert cache.units is not None
        pages, slots, _ = cache.units
        extent = cache.capacity(TABLES, 1)
        if run <= 1 + pages:
            return 0
        units = min(max(0, extent - 1) // pages, (run - 1) // (pages + slots))
        held = units * slots
        if run - held > extent:
            held = min(run - extent, (max(0, extent - 1) // pages) * slots)
        return held
    most, held = runs(runner, cache)
    if cache.units is None or held == 0:
        return 0
    pages, slots, _ = cache.units
    extent = cache.capacity(TABLES, 1)
    packed_blocks = min(run * held // most, run - 2)
    while run - packed_blocks + -(-packed_blocks // slots) * pages > extent:
        packed_blocks -= 1
    return packed_blocks


def is_paged(group: engine.decoder.Group) -> bool:
    """Whether vLLM pages the group: the engine holds a state group a sequence."""
    return not isinstance(group.kind, engine.decoder.Kind.State)


def group_bytes(cache: engine.decoder.CacheSpec, group: engine.decoder.Group) -> int:
    """Bytes of a block of one engine block of `group`: a page of each of its layers."""
    return len(group.layers) * cache.pools[group.pool].bytes


def describe(runner: Runner) -> dict[str, KVCacheLayerConfig]:
    match runner.model:
        case None:
            raise RuntimeError("load_model must precede cache configuration")
        case Media():
            return {}
        case Decoder(model=loaded):
            if loaded is None:
                raise RuntimeError(RELEASED)
            cache = loaded.cache
        case _:
            assert_never(runner.model)
    # PyTorch exposes its named dtypes through an untyped module lookup.
    dtype = cast("torch.dtype", getattr(torch, loaded.kv_cache))
    pages = Pages.of(cache, runner)
    config = runner.vllm_config.cache_config
    layers: dict[str, KVCacheLayerConfig] = {}
    for group, names in zip(cache.groups, layer_names(cache), strict=True):
        pool = cache.pools[group.pool]
        shape = {
            "block_size": pool.block * pages.span,
            "num_kv_heads": 1,
            "head_size": 1,
            "dtype": dtype,
        }
        match group.kind:
            case engine.decoder.Kind.State() if not pages.snapshots:
                # The engine keeps a state a sequence beside vLLM's pages.
                continue
            case engine.decoder.Kind.State():
                spec: KVCacheSpec = MambaSpec(
                    block_size=config.mamba_block_size or config.block_size,
                    shapes=((group_bytes(cache, group),),),
                    dtypes=(torch.uint8,),
                    page_size_padded=pages.page,
                )
                layer = KVCacheLayerConfig(
                    manager_config=ManagerConfig(
                        MambaManager,
                        MambaManager.Params(mamba_cache_mode=config.mamba_cache_mode),
                    ),
                    spec=spec,
                )
            case engine.decoder.Kind.Paged():
                spec = AttentionSpec(**shape, page_size_padded=pages.page)
                match group.window:
                    case None:
                        mgr_cfg = ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
                    case engine.decoder.Window.Sliding(positions=positions):
                        mgr_cfg = window.config(positions)
                    case engine.decoder.Window.Groups(size=size, count=1):
                        mgr_cfg = window.config(size, aligned=True)
                    case engine.decoder.Window.Groups(size=size, count=count):
                        mgr_cfg = window.config(size * count)
                layer = KVCacheLayerConfig(manager_config=mgr_cfg, spec=spec)
            case _:
                raise NotImplementedError("the plugin pages only attention and state groups")
        layers |= dict.fromkeys(names, layer)
    return layers


def available(runner: Runner) -> int:
    model = runner.model
    if model is None:
        raise RuntimeError("load_model must precede cache configuration")
    spec = describe(runner)
    if not spec:
        return 0
    config = runner.vllm_config.cache_config
    device = model.device
    memory = device.available
    if config.kv_cache_memory_bytes is not None:
        if config.kv_cache_memory_bytes > memory:
            raise ValueError("requested KV memory exceeds available memory")
        memory = config.kv_cache_memory_bytes
    else:
        memory -= int(device.capacity * (1 - config.gpu_memory_utilization))
    match model:
        case Decoder(model=engine.Decoder(cache=cache) as loaded):
            # The state groups' pages and the tables' spare pages come from the same memory, once a
            # cache; vLLM counts a block's bytes as one page, the engine allocates its pages.
            memory -= state_bytes(cache, sequences(runner, cache)) + cache.block_bytes(TABLES)[1]
            pages = Pages.of(cache, runner)
            # A cache layer or lane addresses its pages by I32 byte offsets, each chip's of its own
            # run when the cache keeps each block on one chip.
            share = loaded.chips if cache.copies == engine.decoder.Copies.ONE else 1
            run, held = runs(runner, cache)
            max_blocks = min(
                [
                    (run * share if held else cache.capacity(TABLES, share)) // pages.span,
                    *(
                        (2**31) // cache.pools[group.pool].bytes
                        for group in cache.groups
                        if not is_paged(group) and pages.snapshots
                    ),
                ]
            )
            snapshots = pages.snapshots and config.enable_prefix_caching
            # A packed run's blocks share its pages.
            per = pages.bytes(cache, snapshots, loaded.chips) * cache.capacity(TABLES, 1) / run
            blocks = min(int(max(0, memory) // per), max_blocks)
            return runner.selection.capacity(blocks) * pages.page
        case Media():
            block_bytes = sum(layer.spec.page_size_bytes for layer in spec.values())
            max_blocks = min((2**31) // layer.spec.page_size_bytes for layer in spec.values())
            return max(0, min(memory, max_blocks * block_bytes))
        case Decoder():
            raise RuntimeError(RELEASED)
        case _:
            assert_never(model)


def initialize(runner: Runner, config: KVCacheConfig) -> None:
    from furiosa_opt_vllm.states import InputBatch

    model = runner.model
    if model is None:
        raise RuntimeError("load_model must precede cache configuration")
    settings = runner.vllm_config.model_config
    scheduler = runner.vllm_config.scheduler_config
    batch = InputBatch(
        max_num_reqs=scheduler.max_num_seqs,
        max_model_len=settings.max_model_len,
        vocab_size=settings.get_vocab_size(),
        vllm_config=runner.vllm_config,
        is_pooling_model=runner.pooler is not None,
    )
    match model:
        case Media():
            if config.kv_cache_groups:
                raise ValueError("the encoder has no persistent cache")
        case Decoder(model=loaded):
            if loaded is None:
                raise RuntimeError(RELEASED)
            expected = describe(runner)
            runner.tables = tables(loaded.cache, config)
            runner.paged = [is_paged(group) for group in loaded.cache.groups]
            pages = Pages.of(loaded.cache, runner)
            caching = runner.vllm_config.cache_config.enable_prefix_caching
            block = runner.vllm_config.cache_config.block_size
            runner.paging = Paging(pages.span, block if pages.snapshots and caching else None)
            running = runner.vllm_config.scheduler_config.max_num_seqs
            kept = sequences(runner, loaded.cache)
            if running > kept:
                raise ValueError(
                    f"the model keeps the state of {kept} sequences, so "
                    + f"max_num_seqs={running} runs too many at once"
                )
            if config.num_blocks <= 0:
                raise ValueError("the scheduler must allocate at least one cache block")
            if any(
                assigned(group, name) != expected[name].spec
                or group.manager_config != expected[name].manager_config
                for group in config.kv_cache_groups
                for name in group.layer_names
            ):
                raise ValueError("vLLM's cache spec differs from the loaded model's")
            blocks = config.num_blocks * pages.span
            if loaded.cache.copies == engine.decoder.Copies.ONE:
                if pages.span != 1:
                    raise ValueError(
                        "a cache that keeps each block on one chip pages one engine block "
                        + "a vLLM block"
                    )
                # Each chip holds an equal run of the blocks; vLLM allocates none past the runs.
                blocks -= blocks % loaded.chips
            run = blocks // loaded.chips
            one = loaded.cache.copies == engine.decoder.Copies.ONE
            is_dynamic = one and dynamic(runner, loaded.cache)
            held = packed(runner, loaded.cache, run) if one else 0
            cache_kwargs: dict[str, object] = {
                "snapshots": config.num_blocks if runner.paging.snapshots else 0,
                "tables": TABLES,
                "packed": held,
            }
            if is_dynamic and held:
                cache_kwargs["dynamic"] = True
            runner.cache = engine.decoder.Cache(loaded.cache, blocks, **cache_kwargs)  # pyright: ignore[reportArgumentType]
            if held:
                logger.info(
                    "Cache of fixed lanes (%s): %d blocks a chip in %d pages: class 0 %d a page "
                    + "each, class 1 %d packed in units",
                    "dynamic" if is_dynamic else "static",
                    run,
                    loaded.cache.capacity(TABLES, 1),
                    run - held,
                    held,
                )
            runner.sequences = Sequences()
        case _:
            assert_never(model)
    runner.input_batch = batch
    runner.selection.allocate(config.num_blocks, runner.requests)


def publish(runner: Runner, config: KVCacheConfig) -> None:
    """States, for the KV connector and vLLM's scheduler, the chips of the runner's decoder when its
    cache keeps each block on one chip, and the classes of the blocks `config` allocates when its
    units pack a table's blocks (`spread.publish`)."""
    match runner.model:
        case Decoder(model=engine.Decoder(cache=cache) as loaded) if (
            cache.copies == engine.decoder.Copies.ONE
        ):
            run = config.num_blocks // loaded.chips
            held = packed(runner, cache, run)
            classes = None
            if held and cache.units is not None:
                unit_pages, unit_slots, unit_groups = cache.units
                units = set(unit_groups)
                named = tables(cache, config)
                packing = {table for group, table in enumerate(named) if group in units}
                groups = tuple(
                    int(group in packing) for group in range(len(config.kv_cache_groups))
                )
                unit_geom = (unit_pages, unit_slots) if dynamic(runner, cache) else None
                classes = spread.Classes(
                    ((1, run - held), (run - held, run)), groups, units=unit_geom
                )
            spread.publish(
                runner.vllm_config,
                loaded.chips,
                mirror.alone(loaded),
                loaded.prefix,
                classes,
                pieces=getattr(loaded, "max_prompt_pieces", None),
            )
        case _:
            pass


def zero(runner: Runner, blocks: list[int] | None) -> None:
    """Writes zeros over the pages that `blocks`, the blocks vLLM's step takes anew, hold where the
    cache's tables share storage (`engine.decoder.Cache.shared_pages`), as one transfer after the
    copies submitted before on those bytes; a failed one fails the next call on them."""
    cache = runner.cache
    if not blocks or cache is None or not isinstance(runner.model, Decoder):
        return
    pages = cache.shared_pages(blocks)
    if not pages:
        return
    # Reuse one zeroed host buffer sized to the longest run of newly allocated pages.
    size = max(len(page) for page in pages)
    if runner.zeros is None or len(runner.zeros) < size:
        runner.zeros = engine.HostBuffer(size)
    zeros = runner.zeros
    _ = runner.model.device.to_hbm([(zeros.slice(0, len(page)), page) for page in pages])


def tables(cache: engine.decoder.CacheSpec, config: KVCacheConfig) -> list[int | None]:
    """For each group of `cache`, the vLLM group whose block table a request names its blocks
    by, or `None` for a state group vLLM does not page; refuses vLLM groups that hold other
    layers than the groups', or split a group's."""
    held = [set(group.layer_names) for group in config.kv_cache_groups]
    names = [set(layers) for layers in layer_names(cache)]
    found: list[int | None] = []
    for group, layers in zip(cache.groups, names, strict=True):
        holding = [index for index, group in enumerate(held) if layers <= group]
        match holding:
            case [index]:
                found.append(index)
            case [] if not is_paged(group):
                found.append(None)
            case _:
                raise ValueError("vLLM's cache groups split a group of the loaded model's")
    paged = [layers for layers, table in zip(names, found, strict=True) if table is not None]
    if set().union(*held) != set().union(*paged):
        raise ValueError("vLLM's cache groups differ from the loaded model's")
    return found


@dataclass(frozen=True, slots=True)
class Paging:
    """The engine blocks one vLLM block of a paged group spans, and the positions a vLLM block holds
    when its state groups' blocks hold the snapshots of cached prefixes, else `None`."""

    span: int
    snapshots: int | None

    @property
    def restores(self) -> bool:
        """Whether a request admitted after a cached prefix restores what the engine holds of it at
        its first call: its state groups' snapshots."""
        return self.snapshots is not None


def rows(runner: Runner, req_id: str) -> list[list[int]]:
    """The block IDs `req_id` names for each group of the runner's cache: the engine blocks of
    its block table of the vLLM group holding a paged group's layer (the table itself when a vLLM
    block is one engine block), or its state block of a state group."""
    blocks, span = runner.requests[req_id].block_ids, runner.paging.span
    model = runner.model
    if not isinstance(model, Decoder) or model.model is None:
        raise RuntimeError("a paged call runs a loaded decoder")
    return [
        (
            blocks[table]
            if span == 1
            else [block * span + within for block in blocks[table] for within in range(span)]
        )
        if paged and table is not None
        else [runner.slots[req_id]]
        for paged, table in zip(runner.paged, runner.tables, strict=True)
    ]


def mirrors(runner: Runner, req_id: str) -> list[list[list[int]]]:
    """The mirrors `req_id` leases this step, as `rows` names its blocks: for each chip, empty on
    its owner's, the blocks of each paged group's vLLM table and none of another group's; empty
    when its rows run on its owner alone."""
    lease = runner.leases.get(req_id)
    model = runner.model
    if lease is None:
        return []
    if not isinstance(model, Decoder) or model.model is None:
        raise RuntimeError("a paged call runs a loaded decoder")
    return [
        [
            tables[table] if paged and table is not None else []
            for paged, table in zip(runner.paged, runner.tables, strict=True)
        ]
        if tables
        else []
        for tables in lease
    ]


def snapshot(runner: Runner, req_id: str, end: int) -> list[int]:
    """The snapshot blocks of each state group in which `req_id`'s state after its first `end`
    positions lies: its blocks where a cached prefix of `end` positions ends, none unless `end`
    ends a block of one or vLLM holds no block there."""
    held, model = runner.paging.snapshots, runner.model
    if held is None or end <= 0 or end % held:
        return []
    if not isinstance(model, Decoder) or model.model is None:
        raise RuntimeError("a paged call runs a loaded decoder")
    blocks = runner.requests[req_id].block_ids
    named = [
        blocks[table][end // held - 1]
        for paged, table in zip(runner.paged, runner.tables, strict=True)
        if not paged and table is not None
    ]
    # vLLM's block 0 is its null block, a block it does not hold.
    return [] if 0 in named else named


@final
@dataclass(slots=True)
class Sequences:
    """The requests whose block IDs the engine's cache keeps between calls: each live request's
    number there, and what its next call names of its blocks beside those the cache keeps: every
    one when it starts (`None`), else the IDs each vLLM table took since its last call."""

    numbers: dict[str, int] = field(default_factory=dict)
    pending: dict[str, list[list[int]] | None] = field(default_factory=dict)
    counter: Iterator[int] = field(default_factory=itertools.count)

    def start(self, req_id: str) -> int | None:
        """Number `req_id` anew, its next call naming every block ID it holds; the number it held
        before, which the cache forgets."""
        held = self.numbers.get(req_id)
        self.numbers[req_id] = next(self.counter) % 2**32
        self.pending[req_id] = None
        return held

    def append(self, req_id: str, blocks: Sequence[list[int]]) -> None:
        """`req_id`'s vLLM tables took `blocks`, a list for each table, which its next call names
        after the cache's."""
        if req_id not in self.pending:
            self.pending[req_id] = [list(table) for table in blocks]
            return
        pending = self.pending[req_id]
        if pending is None:
            return
        for held, added in zip(pending, blocks, strict=True):
            held.extend(added)

    def end(self, req_ids: Iterable[str]) -> list[int]:
        """Forget `req_ids`, which ended; the numbers they held, which the cache forgets."""
        numbers: list[int] = []
        for req_id in req_ids:
            if (number := self.numbers.pop(req_id, None)) is not None:
                numbers.append(number)
            _ = self.pending.pop(req_id, None)
        return numbers

    def name(self, runner: Runner, req_id: str) -> tuple[int, list[list[int]] | None, bool]:
        """`req_id`'s number, the engine block IDs its call names (`None` for none) and whether
        they start its sequence: every one of each group at its first call (`rows`), else those
        each group took since its last; a later call of the same step names none."""
        number = self.numbers[req_id]
        if req_id not in self.pending:
            return number, None, False
        if (added := self.pending.pop(req_id)) is None:
            return number, rows(runner, req_id), True
        return number, appended(runner, added), False


def appended(runner: Runner, added: list[list[int]]) -> list[list[int]]:
    """The engine block IDs each group of the runner's cache names of `added`, the IDs each vLLM
    table took, as `rows` names them: none of a state group, whose slot a sequence's start names."""
    span, model = runner.paging.span, runner.model
    if not isinstance(model, Decoder) or model.model is None:
        raise RuntimeError("a paged call runs a loaded decoder")
    return [
        (
            added[table]
            if span == 1
            else [block * span + within for block in added[table] for within in range(span)]
        )
        if paged and table is not None
        else []
        for paged, table in zip(runner.paged, runner.tables, strict=True)
    ]
