"""The sliding windows the plugin pages through vLLM, and where a cached prompt keeps their tails.

- vLLM shares a windowed group's cached prefix only where the group kept the window's tail, the
  blocks the next position attends to, and keeps it only where a later request can resume: a
  prompt's end, and where a request continued past a prefix that another prompt cached.
- A multi-turn client renders the end of its last prompt again on its next turn, so the next prompt
  leaves the last one a few hundred positions before its end, where no window kept its tail, and the
  turn computes its whole history again.
- So each such position keeps the tails at every block boundary of the `TAIL` positions before it
  too: a prompt that leaves a cached one there resumes at the last boundary before it leaves, from
  the device's blocks or the host tier's, which keeps the tails the same mask names.
- A group whose rows read only within their own group of positions, the groups starting at
  multiples of its window, keeps no tail: a cached prefix ends at such a multiple, where its window
  is empty.
- A session whose prompts leave the last one earlier than `TAIL` leaves each about as early: a
  prompt that left the one before it there keeps the tails around the same distance before its
  own end (`Exits`), where the session's next prompt resumes.
- A request also keeps the tails where it resumed. The tails it passed, those of the `TAIL`
  positions below that point which it does not keep, no later prompt of its session reads.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, final

from typing_extensions import override
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import ManagerConfig

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
    from vllm.v1.request import Request

# Positions before a resumable one whose block boundaries keep the windows' tails as well: in
# multi-turn traffic a next prompt leaves the last within 384 positions of its end 9 times in 10.
TAIL: Final = 384

# Positions before a prompt's end within which `Exits` learns where the next prompt leaves it.
REACH: Final = 1024

# Prompt ends `Exits` remembers, each by the blocks of its last `REACH` positions.
ENDS: Final = 1 << 18


def resumable(boundaries: Iterable[int], alignment: int) -> set[int]:
    """The positions whose tails a cached prompt keeps for `boundaries`: each one's last multiple of
    `alignment` and every multiple of the `TAIL` positions before it."""
    return {
        (boundary - back) // alignment * alignment
        for boundary in boundaries
        for back in range(0, TAIL + 1, alignment)
        if back <= boundary
    }


@final
@dataclass(slots=True)
class Kept:
    """A request's positions beside its prompt's end, 0 for none: its learned `boundary` and vLLM's
    `junction` of its latest lookup, whose tails it keeps with the `TAIL` positions before each,
    and where it `resumed`, whose tails alone it keeps."""

    boundary: int = 0
    junction: int = 0
    resumed: int = 0


@final
@dataclass(slots=True)
class Exits:
    """Where each cached prompt ends, by the hash of each block of its last `REACH` positions:
    blocks of `block` positions, hashed every `hashed`; and each waiting or running request's
    `Kept` positions."""

    block: int
    hashed: int
    ends: OrderedDict[BlockHash, int] = field(default_factory=OrderedDict)
    kept: dict[str, Kept] = field(default_factory=dict)

    def record(self, request: Request) -> None:
        """Remembers the end of `request`'s prompt, the oldest ends leaving past `ENDS`."""
        step, prompt = self.block // self.hashed, request.num_prompt_tokens
        last = prompt // self.block
        for blocks in range(max(1, last - REACH // self.block + 1), last + 1):
            self.ends[request.block_hashes[blocks * step - 1]] = prompt
            self.ends.move_to_end(request.block_hashes[blocks * step - 1])
        while len(self.ends) > ENDS:
            _ = self.ends.popitem(last=False)

    def keep(self, request: Request, junction: int) -> int:
        """The position vLLM keeps `request`'s tails at, on the device and the host tier: its
        `boundary`, else vLLM's `junction`. `Manager` keeps the device's tails at both."""
        kept = self.kept.get(request.request_id)
        if kept is None:
            kept = self.kept[request.request_id] = Kept(self.boundary(request))
        kept.junction = junction
        return kept.boundary or junction

    def reachable(self, request: Request, replay: Sequence[int]) -> list[int]:
        """vLLM's reachable boundaries of `request`, whose tails it keeps with the `TAIL` positions
        before each: its `replay` boundaries, its learned boundary and vLLM's junction."""
        kept = self.kept.get(request.request_id, Kept())
        return [*replay, *(end for end in (kept.boundary, kept.junction) if end)]

    def positions(self, request: Request, replay: Sequence[int]) -> set[int]:
        """The positions whose tails `request` keeps: its `reachable` ones and where it resumed."""
        positions = resumable(self.reachable(request, replay), self.block)
        positions.add(self.kept.get(request.request_id, Kept()).resumed // self.block * self.block)
        positions.discard(0)
        return positions

    def boundary(self, request: Request) -> int:
        """The position whose tails `request` keeps for its session's next prompt: as far before
        its prompt's end as it left the remembered prompt it follows, when that is earlier than
        `TAIL`; else 0."""
        step, prompt = self.block // self.hashed, request.num_prompt_tokens
        hashes = request.block_hashes
        for blocks in range(min(len(hashes) // step, (prompt - 1) // self.block), 0, -1):
            end = self.ends.get(hashes[blocks * step - 1])
            if end is not None:
                early = end - blocks * self.block
                break
        else:
            return 0
        resumed = (prompt - early) // self.block * self.block + self.block
        return resumed if early > TAIL and 0 < resumed < prompt else 0


class Manager(SlidingWindowManager):
    """vLLM's manager of a windowed group, whose requests keep the tails at their `Exits`
    boundaries beside vLLM's own."""

    # The boundaries of a cache whose manager learns them (`spread.Manager`).
    exits: Exits | None = None

    @override
    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        blocks = self.req_to_blocks.pop(request_id, [])
        self.num_cached_block.pop(request_id, None)
        self._partial_hit_reqs.pop(request_id, None)
        null = self._null_block  # pyright: ignore[reportPrivateUsage]
        return [b for b in blocks if b is not null]

    @override
    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        # vLLM's own first checks: a call that completes no block caches nothing.
        if (
            not type(self).prefix_cacheable(self.manager_config)
            or self.num_cached_block.get(request.request_id, 0) >= num_tokens // self.block_size
        ):
            return
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries
            if self.exits is None
            else self.exits.reachable(request, replay_boundaries),
        )

    @classmethod
    @override
    def reachable_block_mask(
        cls,
        start_block: int,
        end_block: int,
        alignment_tokens: int | None,
        block_size: int,
        manager_config: ManagerConfig,
        retention_interval: int | None = None,
        reachable_boundaries: Sequence[int] = (),
        dcp_world_size: int = 1,
        final_segment_end_block: int | None = None,
    ) -> list[bool] | None:
        """vLLM's mask of the blocks a hit can reach, with a hit at every aligned boundary of the
        `TAIL` positions before each of `reachable_boundaries` as well."""
        boundaries = (
            sorted(resumable(reachable_boundaries, alignment_tokens))
            if alignment_tokens
            else reachable_boundaries
        )
        return super().reachable_block_mask(
            start_block,
            end_block,
            alignment_tokens,
            block_size,
            manager_config,
            retention_interval,
            boundaries,
            dcp_world_size,
            final_segment_end_block,
        )


class AlignedManager(Manager):
    """vLLM's sliding window manager for a group whose rows read only within their own group of
    `sliding_window` positions, starting at its multiples: no cached prefix needs it."""

    @classmethod
    @override
    def prefix_cacheable(cls, config: ManagerConfig) -> bool:
        return False


def config(sliding_window: int, *, aligned: bool = False) -> ManagerConfig:
    """Build a v0.35.0 `ManagerConfig` for a windowed or aligned-window group."""
    return ManagerConfig(
        AlignedManager if aligned else Manager,
        SlidingWindowManager.Params(sliding_window=sliding_window),
    )
