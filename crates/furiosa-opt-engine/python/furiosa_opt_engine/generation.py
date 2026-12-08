"""Shared host-side logits controls for framework generation adapters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Any, TypeAlias, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

Logits: TypeAlias = NDArray[np.float32]
TokenMask: TypeAlias = NDArray[np.bool_]
Processor: TypeAlias = Callable[[Logits], Logits | None]
_T = TypeVar("_T")

_UINT32_MASK = 0xFFFFFFFF
_PHILOX_ROUNDS = 10
_PHILOX_LANES = 4
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_PHILOX_CONTEXT_DOMAIN = 0x574D4358
_PHILOX_TOKEN_DOMAIN = 0x574D544B
_MURMUR3_C1 = 0xCC9E2D51
_MURMUR3_C2 = 0x1B873593
_MURMUR3_BLOCK_C = 0xE6546B64
_MURMUR3_R1 = 15
_MURMUR3_R2 = 13
_MURMUR3_FINAL_XOR_SHIFT = 16
_MURMUR3_FINALIZER_0 = 0x85EBCA6B
_MURMUR3_FINALIZER_1 = 0xC2B2AE35
_TEXTSEAL_CONTEXT_FINALIZER_BYTES = 4
_TEXTSEAL_TOKEN_FINALIZER_BYTES = 16
_TEXTSEAL_DUAL_KEY_FINALIZER = 20
_TOP_K_CHUNK_SIZE = 4096


@dataclass(slots=True)
class _LogSumExp:
    """Accumulate a scaled row's exponential sum without a vocabulary-sized probability buffer."""

    scaled_maximum: np.float32 = np.float32(-np.inf)
    exponential_sum: np.float32 = np.float32(0.0)

    def add(self, scaled_scores: NDArray[np.float32]) -> bool:
        """Add one in-place scaled chunk; return false when it contains NaN or positive infinity."""
        chunk_maximum = np.max(scaled_scores)
        if np.isnan(chunk_maximum) or np.isposinf(chunk_maximum):
            return False
        if np.isneginf(chunk_maximum):
            return True
        if np.isneginf(self.scaled_maximum):
            self.scaled_maximum = chunk_maximum
        else:
            next_maximum = max(self.scaled_maximum, chunk_maximum)
            # If this chunk raises the maximum, rescale the previous sum by exp(old - new).
            self.exponential_sum *= np.exp(self.scaled_maximum - next_maximum)
            self.scaled_maximum = next_maximum
        np.subtract(scaled_scores, self.scaled_maximum, out=scaled_scores)
        np.exp(scaled_scores, out=scaled_scores)
        self.exponential_sum += scaled_scores.sum(dtype=np.float32)
        return True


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


@dataclass(frozen=True, slots=True)
class WatermarkSampling:
    """Sampling settings a TextSeal watermark applies before selecting a token."""

    temperatures: Sequence[float]
    top_ks: Sequence[int]
    top_ps: Sequence[float]
    min_ps: Sequence[float]
    eligible: Sequence[bool] | None = None

    def __post_init__(self) -> None:
        for name in ("temperatures", "top_ks", "top_ps", "min_ps", "eligible"):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, tuple(values))
        rows = len(self.temperatures)
        if any(len(values) != rows for values in (self.top_ks, self.top_ps, self.min_ps)):
            raise ValueError("WatermarkSampling settings must have matching row counts")
        if self.eligible is not None and len(self.eligible) != rows:
            raise ValueError("WatermarkSampling eligibility must match its row count")
        if any(
            not isinstance(value, Real) or _is_bool(value) or not isfinite(value) or value < 0
            for value in self.temperatures
        ):
            raise ValueError("WatermarkSampling temperatures must be finite and nonnegative")
        if any(not isinstance(value, Integral) or _is_bool(value) for value in self.top_ks):
            raise ValueError("WatermarkSampling top_ks must be integers")
        for name, values in (("top_ps", self.top_ps), ("min_ps", self.min_ps)):
            if any(
                not isinstance(value, Real)
                or _is_bool(value)
                or not isfinite(value)
                or not 0.0 <= value <= 1.0
                for value in values
            ):
                raise ValueError(f"WatermarkSampling {name} must be between 0 and 1")
        if self.eligible is not None and any(
            type(value) not in (bool, np.bool_) for value in self.eligible
        ):
            raise ValueError("WatermarkSampling eligibility values must be booleans")


@dataclass(frozen=True, slots=True)
class TextSealWatermark:
    """SGLang's TextSeal keyed selection strategy, with its native hash and dual-key contract."""

    key: int | Sequence[int]
    key_b: int | Sequence[int] | None = None
    mixing_probability: float | Sequence[float] | None = None
    max_probability: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.key, Sequence) and not isinstance(self.key, (str, bytes)):
            object.__setattr__(self, "key", tuple(self.key))
        if isinstance(self.key_b, Sequence) and not isinstance(self.key_b, (str, bytes)):
            object.__setattr__(self, "key_b", tuple(self.key_b))
        if isinstance(self.mixing_probability, Sequence) and not isinstance(
            self.mixing_probability, (str, bytes)
        ):
            object.__setattr__(self, "mixing_probability", tuple(self.mixing_probability))
        row_counts = {
            len(values)
            for values in (self.key, self.key_b, self.mixing_probability)
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes))
        }
        if len(row_counts) > 1:
            raise ValueError("TextSeal key and mixing sequences must have matching row counts")
        keys = cast(Sequence[int], _values(self.key))
        keys_b = cast(Sequence[int], _values(self.key_b)) if self.key_b is not None else ()
        if self.key_b is None and self.mixing_probability is not None:
            raise ValueError("TextSeal mixing_probability requires key B")
        if self.key_b is not None and self.mixing_probability is None:
            raise ValueError("TextSeal key B requires mixing_probability")
        probabilities = (
            _values(self.mixing_probability) if self.mixing_probability is not None else ()
        )
        probabilities = cast(Sequence[float], probabilities)
        if any(type(key) is not int for key in keys):
            raise ValueError("TextSeal keys must be integers")
        if any(type(key) is not int for key in keys_b):
            raise ValueError("TextSeal key B values must be integers")
        if any(not -(2**63) <= key < 2**63 for key in keys):
            raise ValueError("TextSeal key must fit in signed 64 bits")
        if any(not -(2**63) <= key < 2**63 for key in keys_b):
            raise ValueError("TextSeal key B must fit in signed 64 bits")
        if any(
            not _is_numeric(probability)
            or not isfinite(probability)
            or not 0.0 <= probability <= 1.0
            for probability in probabilities
        ):
            raise ValueError("TextSeal mixing_probability must be between 0 and 1")
        if (
            not isinstance(self.max_probability, Real)
            or _is_bool(self.max_probability)
            or not isfinite(self.max_probability)
            or not 0.0 < self.max_probability <= 1.0
        ):
            raise ValueError("TextSeal max_probability must be greater than 0 and at most 1")

    def apply(
        self,
        logits: Logits,
        contexts: Sequence[Sequence[int]],
        sampling: WatermarkSampling,
        *,
        context_hashes: Sequence[int] | None = None,
    ) -> NDArray[np.bool_]:
        """Select tokens in place on eligible rows; pass hashes to reuse prior context hashing."""
        logits = _validate_mutable_logits(logits)
        rows = logits.shape[0]
        if any(
            len(values) != rows
            for values in (
                contexts,
                sampling.temperatures,
                sampling.top_ks,
                sampling.top_ps,
                sampling.min_ps,
            )
        ):
            raise ValueError("TextSeal settings must have one value per logits row")
        for name, values in (("key", self.key), ("key B", self.key_b)):
            if isinstance(values, Sequence) and len(values) != rows:
                raise ValueError(f"TextSeal {name} must have one value per logits row")
        if isinstance(self.mixing_probability, Sequence) and len(self.mixing_probability) != rows:
            raise ValueError("TextSeal mixing_probability must have one value per logits row")
        if sampling.eligible is not None and len(sampling.eligible) != rows:
            raise ValueError("TextSeal eligibility must have one value per logits row")
        if context_hashes is not None and len(context_hashes) != rows:
            raise ValueError("TextSeal context hashes must have one value per logits row")
        selected = np.zeros(rows, dtype=np.bool_)
        token_id_chunks: tuple[NDArray[np.intp], ...] | None = None
        for row, context in enumerate(contexts):
            if sampling.eligible is not None and not sampling.eligible[row]:
                continue
            temperature = sampling.temperatures[row]
            top_k = sampling.top_ks[row]
            width = logits.shape[1] if top_k <= 0 else min(top_k, logits.shape[1])
            if (
                temperature > 0
                and width < logits.shape[1]
                and width <= _TOP_K_CHUNK_SIZE
                and token_id_chunks is None
            ):
                token_id_chunks = _top_k_chunk_ids(logits.shape[1])
            candidate_ids, probabilities = _truncate_probabilities(
                logits[row],
                temperature,
                top_k,
                sampling.top_ps[row],
                sampling.min_ps[row],
                token_id_chunks=token_id_chunks,
            )
            if not probabilities.size:
                raise ValueError("TextSeal sampling settings leave no selectable token")
            if float(probabilities.max()) > self.max_probability:
                continue
            if context_hashes is None:
                context_hash = _textseal_context_hash(context)
            else:
                value = context_hashes[row]
                if (
                    not isinstance(value, Integral)
                    or _is_bool(value)
                    or not 0 <= value <= _UINT32_MASK
                ):
                    raise ValueError("TextSeal context hashes must fit in unsigned 32 bits")
                context_hash = int(value)
            key = _row_value(self.key, row)
            key_b = _row_value(self.key_b, row) if self.key_b is not None else None
            if key_b is not None:
                mix = _textseal_hash(
                    (
                        key & _UINT32_MASK,
                        (key >> 32) & _UINT32_MASK,
                        key_b & _UINT32_MASK,
                        (key_b >> 32) & _UINT32_MASK,
                        context_hash,
                    ),
                    finalizer=_TEXTSEAL_DUAL_KEY_FINALIZER,
                )
                if self.mixing_probability is None:
                    raise ValueError("TextSeal key B requires mixing_probability")
                mixing_probability = float(_row_value(self.mixing_probability, row))
                if mix >= int(mixing_probability * 2**32):
                    key = key_b
            unsigned_ids = (
                candidate_ids.view(np.uint64)
                if candidate_ids.dtype.itemsize == np.dtype(np.uint64).itemsize
                else candidate_ids.astype(np.uint64)
            )
            token_hashes = _textseal_token_hashes(key, context_hash, unsigned_ids)
            log_uniform = _textseal_log_uniform(token_hashes)
            scores = log_uniform / probabilities
            token = int(candidate_ids[int(np.argmax(scores))])
            logits[row].fill(-np.inf)
            logits[row, token] = 0.0
            selected[row] = True
        return selected


Watermark: TypeAlias = GumbelWatermark | DualKeyGumbelWatermark | TextSealWatermark


def apply_textseal_watermark(
    scores: NDArray[np.floating],
    watermark: TextSealWatermark,
    contexts: Sequence[Sequence[int]],
    sampling: WatermarkSampling,
    *,
    context_hashes: Sequence[int] | None = None,
) -> tuple[Logits, TokenMask]:
    """Select TextSeal tokens; optional precomputed hashes must match `contexts` row by row."""
    if scores.ndim != 2 or scores.shape[1] == 0:
        raise ValueError("scores must have shape [rows, nonempty vocabulary]")
    result = np.array(scores, dtype=np.float32, copy=True)
    selected = watermark.apply(
        result,
        contexts,
        sampling,
        context_hashes=context_hashes,
    )
    return result, selected


def apply_logits_controls(
    scores: NDArray[np.floating],
    *,
    allowed: NDArray[np.bool_] | None = None,
    processors: Sequence[Processor] = (),
) -> Logits:
    """Apply common processors and token constraints to `[rows, vocabulary]` scores.

    Processors receive a writable FP32 copy and may mutate it or return a replacement. The allowed
    mask is applied afterward, so a processor cannot re-enable a constrained token. Watermark
    strategies expose their own `apply` methods because each strategy needs distinct row state.
    """
    if scores.ndim != 2 or scores.shape[1] == 0:
        raise ValueError("scores must have shape [rows, nonempty vocabulary]")
    result = np.array(scores, dtype=np.float32, copy=True)
    apply_logits_controls_in_place(
        result,
        allowed=allowed,
        processors=processors,
    )
    return result


def apply_logits_controls_in_place(
    scores: Logits,
    *,
    allowed: NDArray[np.bool_] | None = None,
    processors: Sequence[Processor] = (),
) -> None:
    """Apply shared controls to a writable FP32 framework buffer without copying its scores."""
    if scores.ndim != 2 or scores.shape[1] == 0:
        raise ValueError("scores must have shape [rows, nonempty vocabulary]")
    if scores.dtype != np.float32 or not scores.flags.writeable:
        raise ValueError("in-place logits controls require a writable FP32 array")

    shape, strides = scores.shape, scores.strides
    for processor in processors:
        replacement = processor(scores)
        if scores.shape != shape:
            raise ValueError("a logits processor changed the score shape")
        if scores.strides != strides:
            raise ValueError("a logits processor changed the score strides")
        if scores.dtype != np.float32 or not scores.flags.writeable:
            raise ValueError("a logits processor changed score dtype or writability")
        if replacement is not None:
            replacement = np.asarray(replacement, dtype=np.float32)
            if replacement.shape != scores.shape:
                raise ValueError("a logits processor changed the score shape")
            if not (
                np.shares_memory(replacement, scores)
                and replacement.ctypes.data == scores.ctypes.data
                and replacement.strides == scores.strides
            ):
                # A shifted or strided shared view does not have the framework buffer's row layout.
                scores[...] = replacement

    if allowed is not None:
        if allowed.shape != scores.shape:
            raise ValueError("allowed-token mask must match the score shape")
        mask = np.asarray(allowed, dtype=np.bool_)
        if np.any(~mask.any(axis=1)):
            raise ValueError("every logits row must allow at least one token")
        scores[~mask] = -np.inf
    _validate_score_rows(scores)


def textseal_context_hashes(contexts: Sequence[Sequence[int]]) -> list[int]:
    """Hash each context with SGLang's TextSeal Murmur3 context contract."""
    return [_textseal_context_hash(context) for context in contexts]


def _values(value: _T | Sequence[_T]) -> Sequence[_T]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return cast(Sequence[_T], value)
    return (cast(_T, value),)


def _row_value(values: _T | Sequence[_T], row: int) -> _T:
    if isinstance(values, Sequence):
        return values[row]
    return values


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


def _murmur3_mix(state: int, value: int) -> int:
    mask = _UINT32_MASK
    value = (value * _MURMUR3_C1) & mask
    value = ((value << _MURMUR3_R1) | (value >> (32 - _MURMUR3_R1))) & mask
    value = (value * _MURMUR3_C2) & mask
    state ^= value
    state = ((state << _MURMUR3_R2) | (state >> (32 - _MURMUR3_R2))) & mask
    return (state * 5 + _MURMUR3_BLOCK_C) & mask


def _fmix32(value: int) -> int:
    mask = _UINT32_MASK
    value ^= value >> _MURMUR3_FINAL_XOR_SHIFT
    value = (value * _MURMUR3_FINALIZER_0) & mask
    value ^= value >> _MURMUR3_R2
    value = (value * _MURMUR3_FINALIZER_1) & mask
    return value ^ (value >> _MURMUR3_FINAL_XOR_SHIFT)


def _textseal_hash(words: Sequence[int], *, finalizer: int) -> int:
    state = 0
    for word in words:
        state = _murmur3_mix(state, int(word) & _UINT32_MASK)
    return _fmix32(state ^ finalizer)


def _textseal_token_hashes(
    key: int, context_hash: int, tokens: NDArray[np.uint64]
) -> NDArray[np.uint64]:
    mask = np.uint64(_UINT32_MASK)
    seed_state = 0
    for word in (key & _UINT32_MASK, (key >> 32) & _UINT32_MASK, context_hash):
        seed_state = _murmur3_mix(seed_state, word)
    value = (tokens * np.uint64(_MURMUR3_C1)) & mask
    value = ((value << np.uint64(_MURMUR3_R1)) | (value >> np.uint64(32 - _MURMUR3_R1))) & mask
    value = (value * np.uint64(_MURMUR3_C2)) & mask
    token_state = value ^ np.uint64(seed_state)
    token_state = (
        (token_state << np.uint64(_MURMUR3_R2)) | (token_state >> np.uint64(32 - _MURMUR3_R2))
    ) & mask
    token_state = (token_state * np.uint64(5) + np.uint64(_MURMUR3_BLOCK_C)) & mask
    token_state ^= np.uint64(_TEXTSEAL_TOKEN_FINALIZER_BYTES)
    token_state ^= token_state >> np.uint64(_MURMUR3_FINAL_XOR_SHIFT)
    token_state = (token_state * np.uint64(_MURMUR3_FINALIZER_0)) & mask
    token_state ^= token_state >> np.uint64(_MURMUR3_R2)
    token_state = (token_state * np.uint64(_MURMUR3_FINALIZER_1)) & mask
    return token_state ^ (token_state >> np.uint64(_MURMUR3_FINAL_XOR_SHIFT))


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


def _is_numeric(value: object) -> bool:
    """Validate caller-supplied numeric values after their annotated sequence boundary."""
    return isinstance(value, (int, float)) and not _is_bool(value)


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


def _textseal_context_hash(context: Sequence[int]) -> int:
    state = 0
    tokens = _context_tokens(context)
    for token in tokens:
        state = _murmur3_mix(state, token & _UINT32_MASK)
    return _fmix32(state ^ (len(tokens) * _TEXTSEAL_CONTEXT_FINALIZER_BYTES))


def _textseal_log_uniform(values: NDArray[np.unsignedinteger]) -> NDArray[np.float32]:
    scale = float(2**32)
    hashed = values.astype(np.uint64, copy=False)
    lower_mask = hashed < (1 << 31)
    result = np.empty(hashed.shape, dtype=np.float32)
    lower = hashed[lower_mask].astype(np.float32)
    result[lower_mask] = np.log((lower + np.float32(0.5)) / np.float32(scale))
    # For hashes near 2**32, float32 rounds `hashed / scale` to one; log1p preserves the small
    # negative value by taking the complement before conversion. Compute only this branch's rows.
    upper = hashed[~lower_mask]
    complement = (_UINT32_MASK - upper).astype(np.float32) + np.float32(0.5)
    result[~lower_mask] = np.log1p(-complement / np.float32(scale))
    return result


def _top_k_chunk_ids(vocabulary: int) -> tuple[NDArray[np.intp], ...]:
    return tuple(
        np.arange(start, min(start + _TOP_K_CHUNK_SIZE, vocabulary), dtype=np.intp)
        for start in range(0, vocabulary, _TOP_K_CHUNK_SIZE)
    )


def _truncate_probabilities(
    logits: NDArray[np.floating],
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    *,
    token_id_chunks: tuple[NDArray[np.intp], ...] | None = None,
) -> tuple[NDArray[np.intp], NDArray[np.float32]]:
    empty_ids = np.empty(0, dtype=np.intp)
    empty_probabilities = np.empty(0, dtype=np.float32)
    if temperature <= 0:
        maximum = np.max(logits)
        if not np.isfinite(maximum):
            return empty_ids, empty_probabilities
        return np.array([int(np.argmax(logits))], dtype=np.intp), np.array([1.0], dtype=np.float32)
    vocabulary = len(logits)
    width = vocabulary if top_k <= 0 else min(int(top_k), vocabulary)
    if width == vocabulary:
        # With no finite top-k bound, keep NumPy's stable full-sort path and its tie behavior.
        scaled = np.asarray(logits, dtype=np.float32) / np.float32(temperature)
        scaled_maximum = np.max(scaled)
        if not np.isfinite(scaled_maximum):
            return empty_ids, empty_probabilities
        scaled -= scaled_maximum
        probabilities = np.exp(scaled)
        normalizer = probabilities.sum()
        probabilities /= normalizer
        indices = np.argsort(-probabilities, kind="stable")
        sorted_probabilities = probabilities[indices]
    else:
        # Positive-temperature softmax is monotonic, so top-k ranks raw logits before computing
        # probabilities. Small K keeps at most K candidates plus one chunk: top_k=10 compares no
        # more than 4106 scores per merge, and lower token IDs win cutoff ties. Large K uses one
        # vocabulary partition to avoid revisiting nearly K candidates on every chunk.
        if width > _TOP_K_CHUNK_SIZE:
            partitioned = np.argpartition(logits, vocabulary - width)
            cutoff = logits[partitioned[vocabulary - width]]
            if np.isnan(cutoff) or np.isposinf(cutoff):
                return empty_ids, empty_probabilities
            above_chunks: list[NDArray[np.intp]] = []
            tied_chunks: list[NDArray[np.intp]] = []
            above_count = 0
            tied_count = 0
            scratch = np.empty(min(_TOP_K_CHUNK_SIZE, vocabulary), dtype=np.float32)
            log_sum_exp = _LogSumExp()
            for start in range(0, vocabulary, len(scratch)):
                stop = min(start + len(scratch), vocabulary)
                count = stop - start
                chunk = logits[start:stop]
                above = np.flatnonzero(chunk > cutoff) + start
                if above.size:
                    above_chunks.append(above)
                    above_count += len(above)
                if not np.isneginf(cutoff) and tied_count < width:
                    tied = np.flatnonzero(chunk == cutoff) + start
                    take = tied[: width - tied_count]
                    if take.size:
                        tied_chunks.append(take)
                        tied_count += len(take)
                np.divide(logits[start:stop], np.float32(temperature), out=scratch[:count])
                if not log_sum_exp.add(scratch[:count]):
                    return empty_ids, empty_probabilities
            boundary_count = width - above_count
            if np.isneginf(cutoff):
                # The remaining top-k slots have zero probability, so omit their -inf IDs.
                boundary_count = 0
            tied_ids = np.concatenate(tied_chunks)[:boundary_count] if tied_chunks else empty_ids
            if len(tied_ids) != boundary_count:
                return empty_ids, empty_probabilities
            above_ids = np.concatenate(above_chunks) if above_chunks else empty_ids
            candidate_ids = np.concatenate((above_ids, tied_ids))
            candidate_logits = np.asarray(logits[candidate_ids], dtype=np.float32)
        else:
            candidate_ids = np.empty(0, dtype=np.intp)
            candidate_logits = np.empty(0, dtype=np.float32)
            scratch = np.empty(min(_TOP_K_CHUNK_SIZE, vocabulary), dtype=np.float32)
            log_sum_exp = _LogSumExp()
            if token_id_chunks is None:
                token_id_chunks = _top_k_chunk_ids(vocabulary)
            for chunk_ids in token_id_chunks:
                start = int(chunk_ids[0])
                stop = start + len(chunk_ids)
                chunk_logits = np.asarray(logits[start:stop], dtype=np.float32)
                merged_ids = np.concatenate((candidate_ids, chunk_ids))
                merged_logits = np.concatenate((candidate_logits, chunk_logits))
                if len(merged_ids) > width:
                    cutoff_index = len(merged_ids) - width
                    cutoff = np.partition(merged_logits, cutoff_index)[cutoff_index]
                    above = np.flatnonzero(merged_logits > cutoff)
                    boundary_count = width - len(above)
                    tied = np.flatnonzero(merged_logits == cutoff)
                    tied = tied[np.argsort(merged_ids[tied], kind="stable")[:boundary_count]]
                    keep = np.concatenate((above, tied))
                    candidate_ids = merged_ids[keep]
                    candidate_logits = merged_logits[keep]
                else:
                    candidate_ids = merged_ids
                    candidate_logits = merged_logits

                count = stop - start
                np.divide(logits[start:stop], np.float32(temperature), out=scratch[:count])
                if not log_sum_exp.add(scratch[:count]):
                    return empty_ids, empty_probabilities
        if np.isneginf(log_sum_exp.scaled_maximum):
            return empty_ids, empty_probabilities
        candidate_order = np.lexsort((candidate_ids, -candidate_logits))
        indices = candidate_ids[candidate_order]
        candidate_scaled = candidate_logits[candidate_order] / np.float32(temperature)
        candidate_scaled -= log_sum_exp.scaled_maximum
        sorted_probabilities = np.exp(candidate_scaled) / log_sum_exp.exponential_sum
    cumulative = np.cumsum(sorted_probabilities, dtype=np.float32)
    keep = (cumulative - sorted_probabilities) <= top_p
    keep &= sorted_probabilities >= sorted_probabilities[0] * min_p
    sorted_probabilities = np.where(keep, sorted_probabilities, 0.0)
    total = sorted_probabilities.sum()
    if total == 0:
        return empty_ids, empty_probabilities
    selectable = sorted_probabilities > 0
    indices = indices[selectable]
    sorted_probabilities = sorted_probabilities[selectable]
    sorted_probabilities /= np.float32(total)
    return indices.astype(np.intp, copy=False), sorted_probabilities
