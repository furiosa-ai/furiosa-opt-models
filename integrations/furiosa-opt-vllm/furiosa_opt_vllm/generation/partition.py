"""Group independent owner-local requests to reduce the busiest chip's rows per launch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from furiosa_opt_vllm.states import CachedRequestState

# Fixed launch overhead expressed in equivalent per-chip rows when comparing partition costs.
LAUNCH_OVERHEAD_ROWS: Final = 185
DEFAULT_PROMPT_PIECES: Final = 7
MAX_PROMPT_PAGES: Final = 8
MAX_DECODE_ROWS: Final = 384
MAX_CHUNKS_PER_LAUNCH: Final = 1024


def groups(
    chunks: list[tuple[int, int, int]],
    launch_ends: Callable[[list[tuple[int, int, int]]], Sequence[int]],
    *,
    chips: int = 4,
    block_size: int = 128,
    max_rows_per_chip: int = 768,
    max_prompt_pieces: int = DEFAULT_PROMPT_PIECES,
    keep_batches: bool = False,
) -> list[list[int]]:
    """An empty result keeps one engine call. Each proposed group fits a single native launch."""
    ends = launch_ends(chunks)
    if len(ends) <= 1:
        return []
    original = [range(start, end) for start, end in zip([0, *ends[:-1]], ends, strict=True)]

    def cost(parts: Sequence[Sequence[int]]) -> int:
        total = LAUNCH_OVERHEAD_ROWS * len(parts)
        for part in parts:
            loads = [0] * chips
            for index in part:
                owner, _, rows = chunks[index]
                loads[owner] += rows
            total += max(loads)
        return total

    if keep_batches:
        # Each chip keeps its local rows and their order. Run the largest local batches together.
        by_chip = [[[] for _ in original] for _ in range(chips)]
        for launch, part in enumerate(original):
            for index in part:
                by_chip[chunks[index][0]][launch].append(index)
        for batches in by_chip:
            batches.sort(key=lambda part: -sum(chunks[i][2] for i in part))
        aligned = [
            sorted(i for batch in batches for i in batch)
            for batches in zip(*by_chip, strict=True)
            if any(batches)
        ]
        if cost(aligned) < cost(original) and all(
            list(launch_ends([chunks[i] for i in part])) == [len(part)] for part in aligned
        ):
            return aligned
        return []

    order = sorted(range(len(chunks)), key=lambda i: -chunks[i][2])
    pages = [
        (pos + rows - 1) // block_size - pos // block_size + 1 if rows > 1 else 0
        for _, pos, rows in chunks
    ]
    lower = max(1, (len(chunks) + MAX_CHUNKS_PER_LAUNCH - 1) // MAX_CHUNKS_PER_LAUNCH)
    for chip in range(chips):
        owned = [i for i in order if chunks[i][0] == chip]
        lower = max(
            lower,
            (sum(pages[i] for i in owned) + MAX_PROMPT_PAGES - 1) // MAX_PROMPT_PAGES,
            (sum(chunks[i][2] > 1 for i in owned) + max_prompt_pieces - 1) // max_prompt_pieces,
        )
    best: list[list[int]] = []
    budget = cost(original)
    for count in sorted({lower, len(ends)}):
        if count > len(ends):
            continue
        parts: list[list[int]] = [[] for _ in range(count)]
        loads = [[[0, 0, 0, 0] for _ in range(chips)] for _ in parts]
        for index in order:
            chip, _, rows = chunks[index]
            allowed = [
                j
                for j in range(count)
                if loads[j][chip][0] + rows <= max_rows_per_chip
                and loads[j][chip][1] + (rows > 1) <= max_prompt_pieces
                and loads[j][chip][2] + pages[index] <= MAX_PROMPT_PAGES
                and loads[j][chip][3] + (rows == 1) <= MAX_DECODE_ROWS
            ]
            if not allowed:
                break
            j = min(allowed, key=lambda j: (loads[j][chip][0], len(parts[j]), j))
            load = loads[j][chip]
            load[0] += rows
            load[1] += rows > 1
            load[2] += pages[index]
            load[3] += rows == 1
            parts[j].append(index)
        else:
            parts = [sorted(part) for part in parts if part]
            proposed = cost(parts)
            if proposed < budget and all(
                list(launch_ends([chunks[i] for i in part])) == [len(part)] for part in parts
            ):
                best, budget = parts, proposed
    return best


def hash_prefix(
    staged: list[tuple[str, CachedRequestState, int, int]],
    limit: Callable[[list[int]], int],
    *,
    min_rows: int = 0,
    embedded: bool = False,
) -> list[tuple[str, CachedRequestState, int, int]]:
    """Keep the longest complete-request prefix of `staged` accepted by `limit`."""
    total = sum(count for _, _, _, count in staged)
    if total <= min_rows:
        return staged
    if embedded:
        end = min_rows if min_rows > 0 else limit([-1] * total)
    else:
        ids = [
            req.get_token_id(pos) if pos < req.num_tokens else -1
            for _, req, start, count in staged
            for pos in range(start, start + count)
        ]
        end = limit(ids)
    if end == total:
        return staged
    if end <= 0 or end > total:
        raise ValueError("decoder returned an invalid prefill prefix")
    kept: list[tuple[str, CachedRequestState, int, int]] = []
    taken = 0
    for item in staged:
        rid, req, start, count = item
        if taken + count <= end:
            kept.append(item)
            taken += count
        else:
            if not kept:
                kept.append((rid, req, start, end))
            break
    return kept
