"""Draw sampled rows' tokens from their candidates as vLLM's sampler draws them from whole rows.

- A row's candidates are its vocabulary classes' largest scores, largest first in each class, with
  their token IDs and a bound of each class's: every score the class leaves out is at most it.
- vLLM masks a row with `apply_top_k_top_p`, on this host the Triton (Qrita) kernel: the `k`
  largest scores, the lowest tokens of a tie at the k-th, then the fewest of those whose
  probabilities reach `p`. A row's candidates decide its support when that rule keeps the same
  tokens of them as of the whole row, by margins the kernel's float32 arithmetic cannot cross; any
  other row draws from its whole row through vLLM's own masking.
- The probabilities are vLLM's: the float32 softmax of the masked row, which a softmax of the
  support laid out lane by lane as torch sums a row reproduces bit for bit.
- A draw takes one uniform a row and inverts the support's cumulative probabilities.
- The rows of a step are decided and drawn together, each row on its own thread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numba
import numpy as np
import torch
from vllm.triton_utils import HAS_TRITON
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from numpy.typing import NDArray

# Qrita takes scores within 1e-9 of the k-th for ties of it; a score this close below the k-th
# leaves the row's top-k to the kernel's rounding.
TIE: Final = 1e-8
# The kernel's float32 sums of a top-k set's probabilities lie this close to exact ones.
MASS: Final = 1e-5
# The kernel searches each cut with this many tests, and a cut its last test finds is replaced by
# the next midpoint: a cut is certain by the test before when its two values lie 2^-(STEPS - 1)
# (top-p, bisection) or 3^-(STEPS - 1) (top-k, thirds) of the searched range apart, which this
# module doubles for the kernel's float32 rounding.
STEPS: Final = 18
# The top-k search's range reaches at most this far below the k-th score.
RANGE: Final = 64.0
# The kernel rebuilds the cut's score through float32 log and exp, this far at most from it.
REBUILT: Final = 1e-4
# Lanes of torch's float32 vectors on this host: a row's sum adds lane `token % LANES` in token
# order, then the lanes.
LANES: Final = 16 if torch.backends.cpu.get_cpu_capability() == "AVX512" else 8
# A step's rows are decided on numba's own pool, whose idle threads sleep between steps instead
# of spinning beside the server's.
numba.config.THREADING_LAYER = "workqueue"  # pyright: ignore[reportAttributeAccessIssue]

# The margins in the precision the kernel compares them in.
TIE32: Final = np.float32(TIE)
RANGE32: Final = np.float32(RANGE)
THIRDS32: Final = np.float32(3.0 ** -(STEPS - 2))
HALVES: Final = 2.0 ** -(STEPS - 2)


@dataclass(frozen=True, slots=True)
class Candidates:
    """Rows' candidates: float32 `values` `[rows, classes, depth]`, each class largest first, their
    integer `tokens` of the same shape, and each class's float32 `bounds` `[rows, classes]` of the
    scores it leaves out."""

    values: torch.Tensor
    tokens: torch.Tensor
    bounds: torch.Tensor

    def decidable(self, top_k: torch.Tensor, vocabulary: int) -> torch.Tensor:
        """Whether candidates of this shape may decide a row of each `top_k`: one below the
        vocabulary, and at most `depth - 1` a class; past that some class holds `depth` of the
        `k` largest, so its bound reaches the k-th."""
        classes, depth = self.values.shape[1:]
        return (top_k < vocabulary) & (top_k <= (depth - 1) * classes)


@dataclass(frozen=True, slots=True)
class Parameters:
    """Rows' sampling parameters as vLLM's sampling metadata holds them: float32 `temperature`,
    int32 `top_k` (the vocabulary or more for none), float32 `top_p` (1 for none), and the tokens
    min_tokens bans in each row."""

    temperature: torch.Tensor
    top_k: torch.Tensor
    top_p: torch.Tensor
    banned: Sequence[Sequence[int]]

    def rows(self, rows: Sequence[int]) -> Parameters:
        """The parameters of `rows` alone."""
        return Parameters(
            self.temperature[list(rows)],
            self.top_k[list(rows)],
            self.top_p[list(rows)],
            [self.banned[row] for row in rows],
        )


@dataclass(frozen=True, slots=True)
class Support:
    """A row's distribution: the tokens vLLM may draw and their float32 probabilities."""

    tokens: torch.Tensor
    probabilities: torch.Tensor

    def draw(self, uniform: float) -> int:
        """The token whose cumulative probability first exceeds `uniform` of the total."""
        cumulative = self.probabilities.double().cumsum(0)
        index = int(torch.searchsorted(cumulative, uniform * cumulative[-1], right=True))
        return int(self.tokens[min(index, len(self.tokens) - 1)])


@dataclass(frozen=True, slots=True)
class Supports:
    """Rows' distributions as their candidates decide them: each decided row's first `counts`
    entries of `tokens` `[rows, width]` in token order and their float32 `probabilities`; a count
    of 0 leaves the row to its whole row."""

    tokens: NDArray[np.int64]
    probabilities: NDArray[np.float32]
    counts: NDArray[np.int64]

    @classmethod
    def of(
        cls, tokens: NDArray[np.int64], scores: NDArray[np.float32], counts: NDArray[np.int64]
    ) -> Supports:
        """The distributions of supports given as their `tokens` and their float32 `scores` after
        the ban and the temperature: vLLM's probabilities of them, as `softmax` takes them."""
        return cls(tokens, softmax(tokens, scores, counts), counts)

    def __len__(self) -> int:
        return len(self.counts)

    def __iter__(self) -> Iterator[Support | None]:
        return (self[row] for row in range(len(self)))

    def __getitem__(self, row: int) -> Support | None:
        count = int(self.counts[row])
        if not count:
            return None
        return Support(
            torch.from_numpy(self.tokens[row, :count].copy()),
            torch.from_numpy(self.probabilities[row, :count].copy()),
        )

    def undecided(self) -> list[int]:
        """The rows their candidates leave to their whole rows."""
        return np.flatnonzero(self.counts == 0).tolist()

    def draw(self, uniforms: NDArray[np.float64]) -> NDArray[np.int64]:
        """Each decided row's token of its uniform, as `Support.draw` picks it; -1 elsewhere."""
        return _draw(self.tokens, self.probabilities, self.counts, uniforms)


def decide(
    candidates: Candidates,
    parameters: Parameters,
    vocabulary: int,
    threads: int,
    *,
    exact: bool = False,
) -> Supports:
    """Each row's support from its candidates, where they decide it, the rows on `threads`
    threads. `exact` decides every row whose candidates hold its top-k by float64 arithmetic,
    which differs from vLLM's kernel only where the kernel's search rounds a cut."""
    values = candidates.values.reshape(len(candidates.values), -1).numpy()
    rows = len(values)
    # Certify Triton's top-k/top-p rule only; PyTorch fallback draws from the full logits row.
    if not HAS_TRITON or not rows:
        empty = np.zeros((rows, 1), dtype=np.int64)
        return Supports(empty, empty.astype(np.float32), np.zeros(rows, dtype=np.int64))
    width = max(1, *map(len, parameters.banned))
    banned = np.full((rows, width), -1, dtype=np.int64)
    for row, ids in enumerate(parameters.banned):
        if len(ids):
            banned[row, : len(ids)] = ids
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))  # pyright: ignore[reportAttributeAccessIssue]
    tokens, scores, counts = _decide(
        values,
        candidates.tokens.reshape(rows, -1).numpy(),
        candidates.bounds.numpy(),
        parameters.temperature.numpy().astype(np.float32, copy=False),
        parameters.top_k.numpy().astype(np.int64, copy=False),
        parameters.top_p.numpy().astype(np.float32, copy=False),
        banned,
        vocabulary,
        exact,
    )
    return Supports.of(tokens, scores, counts)


def supported(
    tokens: NDArray[np.int32],
    values: NDArray[np.float32],
    counts: NDArray[np.int32],
    parameters: Parameters,
) -> Supports:
    """The distributions of supports a device decides: each decided row's first `counts` `tokens`
    in token order with their float32 logits `values` `[rows, width]`, which `decide` would find
    from the row's candidates, and vLLM's probabilities of them after the temperature. A count of
    0 leaves the row to its candidates."""
    if not HAS_TRITON:
        counts = np.zeros_like(counts)
    temperature = parameters.temperature.numpy().astype(np.float32, copy=False)
    scores = values / temperature[:, None]
    return Supports.of(tokens.astype(np.int64), scores, counts.astype(np.int64))


def softmax(
    tokens: NDArray[np.int64], scores: NDArray[np.float32], counts: NDArray[np.int64]
) -> NDArray[np.float32]:
    """The float32 softmax of each row whose finite scores are its first `counts` `scores` at its
    `tokens` (token order), as torch computes it over the whole row: each lane holds its tokens'
    scores in token order."""
    probabilities = np.zeros(scores.shape, dtype=np.float32)
    decided = np.flatnonzero(counts)
    if not len(decided):
        return probabilities
    positions, depth = _lanes(tokens, counts, decided, LANES)
    laid = np.full((len(decided), depth, LANES), -np.inf, dtype=np.float32)
    _lay(laid, tokens, scores, counts, decided, positions, LANES)
    summed = torch.from_numpy(laid).reshape(len(decided), -1).softmax(-1, dtype=torch.float32)
    _gather(probabilities, summed.reshape(laid.shape).numpy(), tokens, counts, decided, positions)
    return probabilities


def whole(scores: torch.Tensor, parameters: Parameters) -> Supports:
    """Each row's support from its whole row `[rows, vocab]` of float32 scores, by vLLM's own
    masking; its softmax, as `softmax` takes it of the support."""
    logits = torch.div(scores, parameters.temperature[:, None])
    for row, ids in enumerate(parameters.banned):
        if ids:
            logits[row, list(ids)] = -torch.inf
    masked = apply_top_k_top_p(logits, parameters.top_k.to(torch.int32), parameters.top_p.float())
    return Supports.of(*_finite(masked.numpy()))


@numba.njit(cache=True, parallel=True)
def _finite(masked):
    """Gather finite scores in token order, one vocabulary row per worker."""
    rows, vocabulary = masked.shape
    counts = np.zeros(rows, dtype=np.int64)
    for row in numba.prange(rows):
        count = 0
        for token in range(vocabulary):
            count += np.isfinite(masked[row, token])
        counts[row] = count
    width = max(1, counts.max()) if rows else 1
    tokens = np.zeros((rows, width), dtype=np.int64)
    values = np.full((rows, width), -np.inf, dtype=np.float32)
    for row in numba.prange(rows):
        at = 0
        for token in range(vocabulary):
            score = masked[row, token]
            if np.isfinite(score):
                tokens[row, at] = token
                values[row, at] = score
                at += 1
    return tokens, values, counts


@numba.njit(cache=True, parallel=True)
def _decide(values, tokens, bounds, temperature, top_k, top_p, banned, vocabulary, exact):  # noqa: PLR0912, PLR0913, PLR0915
    """Each row's support from its candidates, in token order, with its scores after the ban and
    the temperature; a count of 0 where the candidates cannot decide the row."""
    rows, entries = values.shape
    width = 1
    for row in range(rows):
        width = max(width, min(top_k[row], entries))
    supported = np.empty((rows, width), dtype=np.int64)
    kept = np.empty((rows, width), dtype=np.float32)
    counts = np.zeros(rows, dtype=np.int64)
    for row in numba.prange(rows):
        # The row's scores in entry order and reordered, and its support's keys, each row's own:
        # a thread reuses the pages it freed, where a step's arrays fault in every page anew.
        scores = np.empty(entries, dtype=np.float32)
        work = np.empty(entries, dtype=np.float32)
        packed = np.empty(entries, dtype=np.int64)
        # vLLM bans, then divides by the temperature, in float32.
        finite, largest = 0, np.float32(-np.inf)
        for at in range(entries):
            score = values[row, at] / temperature[row]
            for ban in banned[row]:
                if tokens[row, at] == ban:
                    score = np.float32(-np.inf)
            scores[at] = score
            work[at] = score
            if score > -np.inf:
                finite += 1
                largest = max(largest, score)
        # Every score a class leaves out, banned or not, is at most its bound.
        hidden = np.float32(-np.inf)
        for bound in bounds[row]:
            hidden = max(hidden, bound / temperature[row])
        k = top_k[row]
        if k >= vocabulary or k > finite:
            continue
        # The k largest scores end `work`, the k-th first of them.
        cut = entries - k
        _select(work, cut)
        kth, following = work[cut], np.float32(-np.inf)
        for at in range(cut):
            if work[at] < kth:
                following = max(following, work[at])
        # The largest score below the k-th, among the candidates and the scores the classes
        # leave out.
        below = max(following, hidden)
        thirds = (largest - kth + RANGE32) * THIRDS32
        if exact:
            # The candidates hold the row's k largest scores.
            if not hidden < kth:
                continue
        elif not (hidden < kth - TIE32 and following <= kth - TIE32 and kth - below > thirds):
            continue
        top = work[cut:]
        top.sort()
        count, taken = 0, k
        if top_p[row] < 1:
            taken = _nucleus(top, np.float64(top_p[row]), exact)
            if not taken:
                continue
        least = top[k - taken]
        if least > kth:
            # The cut lies above the k-th: the kept scores are those at least the last's.
            for at in range(entries):
                if scores[at] >= least:
                    packed[count] = (np.int64(tokens[row, at]) << 16) | at
                    count += 1
        else:
            # The scores above the k-th, and the lowest tokens of its ties.
            ties = 0
            for at in range(entries):
                if scores[at] > kth:
                    packed[count] = (np.int64(tokens[row, at]) << 16) | at
                    count += 1
            for at in range(entries):
                if scores[at] == kth:
                    packed[count + ties] = (np.int64(tokens[row, at]) << 16) | at
                    ties += 1
            packed[count : count + ties].sort()
            count = min(k, count + ties)
        # Token order: a key holds a token above its entry's index.
        support = packed[:count]
        support.sort()
        for at in range(count):
            supported[row, at] = support[at] >> 16
            kept[row, at] = scores[support[at] & 0xFFFF]
        counts[row] = count
    return supported, kept, counts


@numba.njit(cache=True)
def _select(values, rank):
    """Reorder `values` in place so `values[rank]` holds the score of that rank in ascending order,
    none before it larger and none after it smaller."""
    low, high = 0, len(values)
    while high - low > 1:
        first, middle, last = values[low], values[low + (high - low) // 2], values[high - 1]
        if first < middle:
            pivot = middle if middle < last else (last if first < last else first)
        else:
            pivot = first if first < last else (last if middle < last else middle)
        # Three runs: below the pivot, at it, above it.
        below, at, above = low, low, high - 1
        while at <= above:
            value = values[at]
            if value < pivot:
                values[at], values[below] = values[below], value
                below += 1
                at += 1
            elif value > pivot:
                values[at], values[above] = values[above], value
                above -= 1
            else:
                at += 1
        if rank < below:
            high = below
        elif rank > above:
            low = above + 1
        else:
            return


@numba.njit(cache=True)
def _nucleus(top, p, exact):
    """How many of a row's top-k scores `top`, in ascending order, the kernel's top-p search keeps:
    the fewest of the largest whose probabilities reach `p`, where its float32 sums and its
    search's tests cannot cross the cut; 0 elsewhere, or where it keeps all `k`. `exact` counts
    them by this float64 arithmetic alone, all `k` at most."""
    k = len(top)
    level = np.float64(top[k - 1])
    total = 0.0
    for at in range(k):
        total += np.exp(np.float64(top[k - 1 - at]) - level)
    # The probabilities and their sums largest first, until the sum reaches `p`.
    under, cumulative, taken = 0.0, 0.0, 0
    while taken < k:
        under = cumulative
        cumulative += np.exp(np.float64(top[k - 1 - taken]) - level) / total
        if cumulative >= p:
            break
        taken += 1
    taken += 1
    if exact:
        return min(taken, k)
    if taken >= k:
        return 0
    last, after = np.float64(top[k - taken]), np.float64(top[k - 1 - taken])
    certain = (
        cumulative - p > MASS
        and p - under > MASS
        and np.exp(last - level) / total - np.exp(after - level) / total > 1.0 / total * HALVES
        and last - after > REBUILT
    )
    return taken if certain else 0


@numba.njit(cache=True)
def _lanes(tokens, counts, decided, lanes):
    """Each decided row's entry's place in its lane, `token % lanes`, in token order, and the
    deepest lane of them all."""
    positions = np.zeros(tokens.shape, dtype=np.int64)
    depth = 1
    for row in decided:
        filled = np.zeros(lanes, dtype=np.int64)
        for at in range(counts[row]):
            lane = tokens[row, at] % lanes
            positions[row, at] = filled[lane]
            filled[lane] += 1
        depth = max(depth, filled.max())
    return positions, depth


@numba.njit(cache=True)
def _lay(laid, tokens, scores, counts, decided, positions, lanes):
    for slot, row in enumerate(decided):
        for at in range(counts[row]):
            laid[slot, positions[row, at], tokens[row, at] % lanes] = scores[row, at]


@numba.njit(cache=True)
def _gather(probabilities, summed, tokens, counts, decided, positions):
    lanes = summed.shape[2]
    for slot, row in enumerate(decided):
        for at in range(counts[row]):
            probabilities[row, at] = summed[slot, positions[row, at], tokens[row, at] % lanes]


@numba.njit(cache=True)
def _draw(tokens, probabilities, counts, uniforms):
    drawn = np.full(len(counts), -1, dtype=np.int64)
    for row in range(len(counts)):
        count = counts[row]
        if not count:
            continue
        cumulative = np.cumsum(probabilities[row, :count].astype(np.float64))
        at = np.searchsorted(cumulative, uniforms[row] * cumulative[-1], side="right")
        drawn[row] = tokens[row, min(at, count - 1)]
    return drawn
