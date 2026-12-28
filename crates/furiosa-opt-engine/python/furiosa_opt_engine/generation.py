"""Watermark token selection on the host for framework generation adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

Logits: TypeAlias = NDArray[np.float32]

_UINT32_MASK = 0xFFFFFFFF
_PHILOX_ROUNDS = 10
_PHILOX_LANES = 4
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_PHILOX_CONTEXT_DOMAIN = 0x574D4358
_PHILOX_TOKEN_DOMAIN = 0x574D544B


@dataclass(frozen=True, slots=True)
class GumbelWatermark:
    """A Philox keyed Gumbel-max watermark, applied as deterministic token selection."""

    key: int
    context_width: int = 4

    def __post_init__(self) -> None:
        if type(self.key) is not int:
            raise ValueError("Gumbel watermark key must be an integer")
        if not 0 <= self.key < 2**64:
            raise ValueError("Gumbel watermark key must fit in 64 bits")
        if type(self.context_width) is not int:
            raise ValueError("watermark context_width must be an integer")
        if self.context_width < 1:
            raise ValueError("watermark context_width must be positive")

    def apply(self, logits: Logits, contexts: Sequence[Sequence[int]]) -> NDArray[np.intp]:
        logits = _validate_mutable_logits(logits)
        if len(contexts) != logits.shape[0]:
            raise ValueError("one watermark context is required for each logits row")
        _validate_score_rows(logits)
        selected = np.empty(logits.shape[0], dtype=np.intp)
        groups = _philox_group_ids(logits.shape[1])
        for row, context in enumerate(contexts):
            selected[row] = _apply_gumbel_row(
                logits[row], self.key, context, self.context_width, logits.shape[1], groups
            )
        return selected


@dataclass(frozen=True, slots=True)
class DualKeyGumbelWatermark:
    """A dual-key Philox Gumbel strategy with framework-provided per-row key choices."""

    key_a: int
    key_b: int
    context_width: int = 4

    def __post_init__(self) -> None:
        GumbelWatermark(self.key_a, self.context_width)
        GumbelWatermark(self.key_b, self.context_width)

    def apply(
        self,
        logits: Logits,
        contexts: Sequence[Sequence[int]],
        key_b_rows: Sequence[bool],
    ) -> NDArray[np.intp]:
        logits = _validate_mutable_logits(logits)
        if len(contexts) != logits.shape[0]:
            raise ValueError("one watermark context is required for each logits row")
        if len(key_b_rows) != logits.shape[0]:
            raise ValueError("one dual-key choice is required for each logits row")
        if any(type(choice) not in (bool, np.bool_) for choice in key_b_rows):
            raise ValueError("dual-key selections must be booleans")
        _validate_score_rows(logits)
        selected = np.asarray(key_b_rows, dtype=np.bool_)
        tokens = np.empty(logits.shape[0], dtype=np.intp)
        groups = _philox_group_ids(logits.shape[1])
        for row, use_key_b in enumerate(selected):
            key = self.key_b if use_key_b else self.key_a
            tokens[row] = _apply_gumbel_row(
                logits[row], key, contexts[row], self.context_width, logits.shape[1], groups
            )
        return tokens


def _philox_round(
    counter: tuple[int, int, int, int], key: tuple[int, int]
) -> tuple[int, int, int, int]:
    mask = _UINT32_MASK
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(_PHILOX_ROUNDS):
        p0 = _PHILOX_M0 * c0
        p1 = _PHILOX_M1 * c2
        c0, c1, c2, c3 = (
            ((p1 >> 32) ^ c1 ^ k0) & mask,
            p1 & mask,
            ((p0 >> 32) ^ c3 ^ k1) & mask,
            p0 & mask,
        )
        if round_index != _PHILOX_ROUNDS - 1:
            k0 = (k0 + _PHILOX_W0) & mask
            k1 = (k1 + _PHILOX_W1) & mask
    return c0, c1, c2, c3


def _philox_group_ids(vocabulary_size: int) -> NDArray[np.uint64]:
    return np.arange((vocabulary_size + _PHILOX_LANES - 1) // _PHILOX_LANES, dtype=np.uint64)


def _philox_uniforms(
    key: int,
    context: Sequence[int],
    vocabulary_size: int,
    groups: NDArray[np.uint64] | None = None,
) -> NDArray[np.float32]:
    mask = _UINT32_MASK
    key0, key1 = key & mask, key >> 32
    state = (_PHILOX_CONTEXT_DOMAIN, len(context), 0, 0)
    for offset in range(0, len(context), 4):
        block = (
            int(context[offset]) & mask if offset < len(context) else mask,
            int(context[offset + 1]) & mask if offset + 1 < len(context) else mask - 1,
            int(context[offset + 2]) & mask if offset + 2 < len(context) else mask - 2,
            int(context[offset + 3]) & mask if offset + 3 < len(context) else mask - 3,
        )
        context_counter = (
            state[0] ^ block[0],
            state[1] ^ block[1],
            state[2] ^ block[2],
            state[3] ^ block[3],
        )
        state = _philox_round(context_counter, ((key0 ^ offset) & mask, key1))
    mask64 = np.uint64(mask)
    if groups is None:
        groups = _philox_group_ids(vocabulary_size)
    # Four adjacent token IDs share one counter and select its four output lanes.
    # These words begin as mixed scalars/arrays, then NumPy broadcasts them per lane.
    counter_words: Any = (
        groups,
        state[0],
        state[1],
        state[2],
    )
    keys = ((key0 ^ state[3]) & mask, (key1 ^ _PHILOX_TOKEN_DOMAIN) & mask)
    c0, c1, c2, c3 = counter_words
    k0, k1 = keys
    for round_index in range(_PHILOX_ROUNDS):
        p0 = np.uint64(_PHILOX_M0) * c0
        p1 = np.uint64(_PHILOX_M1) * c2
        c0, c1, c2, c3 = (
            ((p1 >> np.uint64(32)) ^ c1 ^ np.uint64(k0)) & mask64,
            p1 & mask64,
            ((p0 >> np.uint64(32)) ^ c3 ^ np.uint64(k1)) & mask64,
            p0 & mask64,
        )
        if round_index != _PHILOX_ROUNDS - 1:
            k0 = (k0 + _PHILOX_W0) & mask
            k1 = (k1 + _PHILOX_W1) & mask
    output = (c0, c1, c2, c3)
    value = np.empty(vocabulary_size, dtype=np.uint64)
    for lane in range(_PHILOX_LANES):
        value[lane::4] = output[lane][: value[lane::4].size]
    # Keep the 24-bit value inside (0, 1), so the Gumbel transform never sees log(0).
    mantissas = value >> np.uint64(8)
    return ((mantissas.astype(np.float64) + 1.0) / (2**24 + 1)).astype(np.float32)


def _context_tokens(context: Sequence[int]) -> list[int]:
    tokens: list[int] = []
    for token in context:
        if not isinstance(token, Integral) or _is_bool(token):
            raise ValueError("watermark contexts must contain integer token IDs")
        value = int(token)
        if not -1 <= value <= _UINT32_MASK:
            raise ValueError("watermark context token IDs must fit in unsigned 32 bits or be -1")
        tokens.append(value)
    return tokens


def _validate_mutable_logits(value: object) -> Logits:
    if not isinstance(value, np.ndarray) or value.ndim != 2 or value.shape[1] == 0:
        raise ValueError("logits must have shape [rows, nonempty vocabulary]")
    if value.dtype != np.float32 or not value.flags.writeable:
        raise ValueError("watermark strategies require a writable FP32 array")
    return cast(Logits, value)


def _is_bool(value: object) -> bool:
    """Reject bools that Python otherwise treats as integers and floating-point numbers."""
    return type(value) is bool


def _validate_score_rows(logits: Logits) -> None:
    # A single row maximum exposes NaN, +inf, and rows whose values are all -inf.
    row_maxima = np.max(logits, axis=1)
    if np.any(np.isnan(row_maxima)) or np.any(np.isposinf(row_maxima)):
        raise ValueError("logits must not contain NaN or +inf")
    if np.any(np.isneginf(row_maxima)):
        raise ValueError("each logits row must allow at least one token")


def _apply_gumbel_row(
    logits: NDArray[np.float32],
    key: int,
    context: Sequence[int],
    context_width: int,
    vocabulary_size: int,
    groups: NDArray[np.uint64],
) -> int:
    context_tokens = _context_tokens(context[-context_width:])
    suffix = [-1] * max(0, context_width - len(context_tokens))
    suffix.extend(context_tokens)
    uniforms = _philox_uniforms(key, suffix, vocabulary_size, groups)
    # Apply the Gumbel transform, -log(-log(U)), in the same buffer used for score addition.
    np.maximum(uniforms, np.finfo(np.float32).tiny, out=uniforms)
    np.log(uniforms, out=uniforms)
    np.negative(uniforms, out=uniforms)
    np.log(uniforms, out=uniforms)
    np.negative(uniforms, out=uniforms)
    np.add(uniforms, logits, out=uniforms)
    return int(np.argmax(uniforms))
