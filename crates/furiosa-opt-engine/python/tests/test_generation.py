"""The engine's shared logits controls preserve row and vocabulary boundaries."""

import warnings

import numpy as np
import pytest

import furiosa_opt_engine as engine
import furiosa_opt_engine.generation as generation
from furiosa_opt_engine.generation import (
    DualKeyGumbelWatermark,
    GumbelWatermark,
    TextSealWatermark,
    WatermarkSampling,
    apply_logits_controls,
    apply_logits_controls_in_place,
    apply_textseal_watermark,
    textseal_context_hashes,
)


def test_generation_is_exposed_as_a_package_module() -> None:
    assert engine.generation is generation
    assert "generation" in engine.__all__
    assert "GumbelWatermark" not in engine.__all__
    assert not hasattr(engine, "GumbelWatermark")


def test_constraints_run_after_processors() -> None:
    scores = np.zeros((2, 4), dtype=np.float32)
    allowed = np.array([[False, True, False, False], [True, False, True, False]])

    def prefer_forbidden(logits: np.ndarray) -> np.ndarray:
        logits[:, 0] = 100
        return logits

    actual = apply_logits_controls(scores, allowed=allowed, processors=[prefer_forbidden])

    assert np.isneginf(actual[0, [0, 2, 3]]).all()
    assert actual[0, 1] == 0
    assert np.isneginf(actual[1, [1, 3]]).all()
    assert actual[1, 0] == 100


def test_gumbel_watermark_is_stable_per_context_and_respects_constraints() -> None:
    watermark = GumbelWatermark(0x12345678, context_width=2)
    scores = np.zeros((1, 8), dtype=np.float32)
    allowed = np.array([[True, True, False, True, True, True, True, True]])

    first = apply_logits_controls(scores, allowed=allowed)
    original = first.copy()
    second = first.copy()
    first_tokens = watermark.apply(first, [[2, 3, 4]])
    second_tokens = watermark.apply(second, [[2, 3, 4]])

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, original)
    np.testing.assert_array_equal(first_tokens, second_tokens)
    assert first[0, 2] == -np.inf
    assert allowed[0, first_tokens[0]]


def test_philox_uniforms_match_lane_known_answers() -> None:
    """Each four-token counter block keeps its four upstream Philox output lanes."""
    actual = generation._philox_uniforms(7, [1], 10)

    np.testing.assert_array_equal(
        actual,
        np.array(
            [
                0.5520787,
                0.77178806,
                0.8815298,
                0.691701,
                0.15792291,
                0.99627227,
                0.560189,
                0.18339203,
                0.9492496,
                0.19835411,
            ],
            dtype=np.float32,
        ),
    )


def test_philox_broadcasts_scalar_counter_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """The vector counter allocates only group IDs, not three broadcast arrays."""
    calls = 0
    original = np.full

    def count_full(*args: object, **kwargs: object) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(generation.np, "full", count_full)
    generation._philox_uniforms(7, [1], 10)

    assert calls == 0


def test_gumbel_precomputes_philox_counter_groups_once_per_batch(monkeypatch) -> None:
    original = generation._philox_group_ids
    vocabularies = []

    def count_groups(vocabulary_size: int) -> np.ndarray:
        vocabularies.append(vocabulary_size)
        return original(vocabulary_size)

    monkeypatch.setattr(generation, "_philox_group_ids", count_groups)
    GumbelWatermark(7).apply(np.zeros((3, 10), dtype=np.float32), [[1], [2], [3]])

    assert vocabularies == [10]


def test_textseal_log_uniform_matches_boundary_known_answers() -> None:
    actual = generation._textseal_log_uniform(
        np.array([0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF], dtype=np.uint64)
    )

    np.testing.assert_array_equal(
        actual,
        np.array(
            [
                -22.8738575,
                -21.7752457,
                -0.69314718,
                -0.69314718,
                -3.49245965e-10,
                -1.16415322e-10,
            ],
            dtype=np.float32,
        ),
    )


def test_textseal_token_hash_mixes_constant_prefix_as_scalars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = generation._murmur3_mix
    calls: list[tuple[int, int]] = []

    def count_mix(state: int, value: int) -> int:
        calls.append((state, value))
        return original(state, value)

    monkeypatch.setattr(generation, "_murmur3_mix", count_mix)
    tokens = np.arange(4096, dtype=np.uint64)
    generation._textseal_token_hashes(0x123456789ABCDEF0, 0xFEDCBA98, tokens)

    assert len(calls) == 3


def test_dual_key_gumbel_uses_framework_key_choices() -> None:
    scores = np.zeros((2, 8), dtype=np.float32)
    contexts = [[1, 2], [3, 4]]
    strategy = DualKeyGumbelWatermark(11, 17, context_width=2)
    actual = scores.copy()
    selected = strategy.apply(actual, contexts, [False, True])
    expected_a = GumbelWatermark(11, 2).apply(scores[:1].copy(), contexts[:1])
    expected_b = GumbelWatermark(17, 2).apply(scores[1:].copy(), contexts[1:])
    np.testing.assert_array_equal(actual, scores)
    np.testing.assert_array_equal(selected, np.concatenate([expected_a, expected_b]))


def test_textseal_watermark_uses_sampling_settings_and_eligibility() -> None:
    scores = np.zeros((2, 8), dtype=np.float32)
    watermark = TextSealWatermark(0x12345678)
    sampling = WatermarkSampling(
        temperatures=[1.0, 1.0],
        top_ks=[8, 8],
        top_ps=[1.0, 1.0],
        min_ps=[0.0, 0.0],
        eligible=[True, False],
    )
    actual, selected = apply_textseal_watermark(
        scores,
        watermark,
        [[2, 3, 4], [2, 3, 4]],
        sampling,
    )
    np.testing.assert_array_equal(selected, [True, False])
    assert np.count_nonzero(np.isfinite(actual[0])) == 1
    np.testing.assert_array_equal(actual[1], scores[1])


def test_textseal_matches_dual_key_truncation_and_probability_oracle() -> None:
    """SGLang's dual-key TextSeal selection retains its exact sampled token and mask contract."""
    scores = np.array(
        [
            [0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.1, 0.7, 0.5, 0.3, -0.2, 0.9, 0.0, 0.2],
            [0.4, 0.1, 0.8, 0.2, 0.7, 0.6, 0.3, 0.5],
        ],
        dtype=np.float32,
    )
    expected = scores.copy()
    expected[1] = -np.inf
    expected[1, 0] = 0.0
    expected[2] = -np.inf
    expected[2, 2] = 0.0
    contexts = [[1, 2], [3, 4], [5, 6], [7, 8]]
    actual, selected = apply_textseal_watermark(
        scores,
        TextSealWatermark(
            key=[17, 23, 31, 43],
            key_b=[19, 29, 37, 47],
            mixing_probability=[0.5] * 4,
            max_probability=0.6,
        ),
        contexts,
        WatermarkSampling(
            temperatures=[1.0, 1.0, 0.8, 1.1],
            top_ks=[8, 4, 5, 8],
            top_ps=[1.0, 0.75, 0.65, 1.0],
            min_ps=[0.0, 0.5, 0.35, 0.0],
            eligible=[True, True, True, False],
        ),
        context_hashes=textseal_context_hashes(contexts),
    )

    np.testing.assert_array_equal(selected, [False, True, True, False])
    np.testing.assert_array_equal(actual, expected)


def test_textseal_reuses_precomputed_context_hashes(monkeypatch: pytest.MonkeyPatch) -> None:
    scores = np.array([[0.0, 0.5, 0.25, 0.75]], dtype=np.float32)
    contexts = [[1, 2, 3]]
    watermark = TextSealWatermark(0x12345678)
    sampling = WatermarkSampling([1.0], [4], [1.0], [0.0])
    hashes = textseal_context_hashes(contexts)
    expected, expected_selected = apply_textseal_watermark(scores, watermark, contexts, sampling)

    def fail_if_recomputed(_context: object) -> int:
        raise AssertionError("the supplied TextSeal context hash should be reused")

    monkeypatch.setattr(generation, "_textseal_context_hash", fail_if_recomputed)
    actual, selected = apply_textseal_watermark(
        scores,
        watermark,
        contexts,
        sampling,
        context_hashes=hashes,
    )

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(selected, expected_selected)


@pytest.mark.parametrize(
    ("watermark", "sampling", "contexts", "scores", "message"),
    [
        (
            TextSealWatermark(key=1, key_b=[2, 3], mixing_probability=[0.5, 0.5]),
            WatermarkSampling([1.0], [0], [1.0], [0.0]),
            [[1]],
            np.zeros((1, 4)),
            "TextSeal key B must have one value",
        ),
        (
            TextSealWatermark(key=1, key_b=2, mixing_probability=[0.25, 0.75]),
            WatermarkSampling([1.0], [0], [1.0], [0.0]),
            [[1]],
            np.zeros((1, 4)),
            "mixing_probability must have one value",
        ),
        (
            TextSealWatermark(key=1),
            WatermarkSampling([1.0], [0], [1.0], [0.0]),
            [[1]],
            np.full((1, 4), -np.inf),
            "no selectable token",
        ),
        (
            TextSealWatermark(key=1),
            WatermarkSampling([1.0], [0], [1.0], [0.0]),
            [[1]],
            np.array([[np.inf, 0.0, 0.0, 0.0]]),
            "no selectable token",
        ),
    ],
)
def test_textseal_rejects_invalid_row_state(
    watermark: TextSealWatermark,
    sampling: WatermarkSampling,
    contexts: list[list[int]],
    scores: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        apply_textseal_watermark(scores, watermark, contexts, sampling)


def test_textseal_rejects_invalid_raw_sampling_settings() -> None:
    with pytest.raises(ValueError, match="temperatures must be finite and nonnegative"):
        WatermarkSampling([-1.0], [1], [1.0], [0.0])


def test_textseal_bounded_top_k_keeps_stable_tie_order() -> None:
    logits = np.array([4.0, 4.0, 4.0, 4.0, -2.0], dtype=np.float32)

    token_ids, probabilities = generation._truncate_probabilities(
        logits, temperature=1.0, top_k=2, top_p=1.0, min_p=0.0
    )

    np.testing.assert_array_equal(token_ids, [0, 1])
    np.testing.assert_allclose(probabilities, [0.5, 0.5], rtol=0, atol=1e-7)


def test_textseal_builds_top_k_chunk_ids_once_per_apply(monkeypatch: pytest.MonkeyPatch) -> None:
    original = generation._top_k_chunk_ids
    vocabularies: list[int] = []

    def count_chunk_builds(vocabulary: int) -> tuple[np.ndarray, ...]:
        vocabularies.append(vocabulary)
        return original(vocabulary)

    monkeypatch.setattr(generation, "_top_k_chunk_ids", count_chunk_builds)
    scores = np.zeros((3, 5000), dtype=np.float32)
    selected = TextSealWatermark(7).apply(
        scores,
        [[1], [2], [3]],
        WatermarkSampling([1.0] * 3, [10, 20, 30], [1.0] * 3, [0.0] * 3),
    )

    assert vocabularies == [5000]
    np.testing.assert_array_equal(selected, [True, True, True])


def test_textseal_wide_top_k_keeps_stable_tie_order() -> None:
    logits = np.zeros(5000, dtype=np.float32)

    token_ids, probabilities = generation._truncate_probabilities(
        logits, temperature=1.0, top_k=4097, top_p=1.0, min_p=0.0
    )

    np.testing.assert_array_equal(token_ids, np.arange(4097))
    np.testing.assert_allclose(probabilities, np.full(4097, 1 / 4097), rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    ("top_k", "top_p"),
    [(20, 0.03), (4500, 0.8)],
    ids=["chunk-merge", "one-shot-partition"],
)
def test_textseal_top_p_matches_full_sort_after_late_maximum(top_k: int, top_p: float) -> None:
    logits = np.linspace(-8.0, 8.0, 5000, dtype=np.float32)
    temperature = 0.7

    actual_ids, actual_probabilities = generation._truncate_probabilities(
        logits, temperature, top_k, top_p, min_p=0.0
    )

    scaled = logits / np.float32(temperature)
    probabilities = np.exp(scaled - np.max(scaled))
    probabilities /= probabilities.sum()
    expected_ids = np.argsort(-probabilities, kind="stable")[:top_k]
    expected_probabilities = probabilities[expected_ids]
    cumulative = np.cumsum(expected_probabilities, dtype=np.float32)
    keep = (cumulative - expected_probabilities) <= top_p
    expected_ids = expected_ids[keep]
    expected_probabilities = expected_probabilities[keep]
    expected_probabilities /= expected_probabilities.sum()

    assert len(expected_ids) < top_k
    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_allclose(actual_probabilities, expected_probabilities, rtol=1e-6, atol=1e-7)


def test_textseal_wide_top_k_omits_zero_probability_ties() -> None:
    logits = np.full(5000, -np.inf, dtype=np.float32)
    logits[:3] = [0.0, 1.0, 2.0]

    token_ids, probabilities = generation._truncate_probabilities(
        logits, temperature=1.0, top_k=4097, top_p=1.0, min_p=0.0
    )

    np.testing.assert_array_equal(token_ids, [2, 1, 0])
    np.testing.assert_allclose(
        probabilities, np.exp([0.0, -1.0, -2.0]) / np.exp([0.0, -1.0, -2.0]).sum()
    )


@pytest.mark.parametrize(
    ("scores", "allowed", "message"),
    [
        (np.zeros(4), None, "scores must have shape"),
        (np.zeros((1, 4)), np.ones((2, 4), dtype=np.bool_), "mask must match"),
        (np.zeros((1, 4)), np.zeros((1, 4), dtype=np.bool_), "allow at least one"),
    ],
)
def test_refuses_invalid_control_shapes(
    scores: np.ndarray,
    allowed: np.ndarray | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        apply_logits_controls(scores, allowed=allowed)


def test_rejects_processor_that_changes_shape() -> None:
    with pytest.raises(ValueError, match="changed the score shape"):
        apply_logits_controls(
            np.zeros((1, 4)), processors=[lambda _scores: np.zeros((1, 3), dtype=np.float32)]
        )


def test_rejects_processor_that_reshapes_scores_in_place() -> None:
    def reshape(scores: np.ndarray) -> None:
        scores.resize((1, 4), refcheck=False)

    with pytest.raises(ValueError, match="changed the score shape"):
        apply_logits_controls(np.zeros((2, 2)), processors=[reshape])


def test_rejects_processor_that_changes_score_strides() -> None:
    def overlap_rows(scores: np.ndarray) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            scores.strides = (0, scores.strides[1])

    with pytest.raises(ValueError, match="changed the score strides"):
        apply_logits_controls(np.zeros((2, 2)), processors=[overlap_rows])


def test_rejects_processor_that_changes_score_dtype() -> None:
    def change_dtype(scores: np.ndarray) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            scores.dtype = np.int32

    with pytest.raises(ValueError, match="changed score dtype"):
        apply_logits_controls(np.zeros((1, 2)), processors=[change_dtype])


def test_rejects_processor_that_makes_scores_read_only() -> None:
    def make_read_only(scores: np.ndarray) -> None:
        scores.setflags(write=False)

    with pytest.raises(ValueError, match="changed score dtype or writability"):
        apply_logits_controls(np.zeros((1, 2)), processors=[make_read_only])


@pytest.mark.parametrize(
    "replacement",
    [
        np.array([[np.nan, 0.0]], dtype=np.float32),
        np.array([[np.inf, 0.0]], dtype=np.float32),
        np.array([[-np.inf, -np.inf]], dtype=np.float32),
    ],
)
def test_rejects_processor_that_leaves_no_selectable_score(replacement: np.ndarray) -> None:
    with pytest.raises(ValueError, match="logits|each logits row"):
        apply_logits_controls(np.zeros((1, 2)), processors=[lambda _scores: replacement])


def test_in_place_controls_reuse_a_framework_owned_score_buffer() -> None:
    scores = np.zeros((1, 4), dtype=np.float32)

    def prefer_token_two(logits: np.ndarray) -> np.ndarray:
        logits[:, 2] = 3.0
        return logits

    apply_logits_controls_in_place(scores, processors=[prefer_token_two])

    np.testing.assert_array_equal(scores, [[0.0, 0.0, 3.0, 0.0]])


@pytest.mark.parametrize(
    ("key", "context_width"),
    [(1.5, 4), (True, 4), (1, 1.5), (1, True)],
)
def test_gumbel_rejects_non_integer_configuration(key: object, context_width: object) -> None:
    with pytest.raises(ValueError):
        GumbelWatermark(key, context_width)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "scores",
    [
        np.array([[np.nan, 0.0]], dtype=np.float32),
        np.array([[np.inf, 0.0]], dtype=np.float32),
        np.array([[-np.inf, -np.inf]], dtype=np.float32),
    ],
)
def test_gumbel_rejects_rows_without_valid_scores(scores: np.ndarray) -> None:
    with pytest.raises(ValueError):
        GumbelWatermark(1).apply(scores, [[1]])


def test_watermark_strategies_reject_invalid_score_shape() -> None:
    scores = np.zeros((1, 0), dtype=np.float32)
    with pytest.raises(ValueError, match="logits must have shape"):
        GumbelWatermark(1).apply(scores, [[1]])
    with pytest.raises(ValueError, match="logits must have shape"):
        DualKeyGumbelWatermark(1, 2).apply(scores, [[1]], [False])
    with pytest.raises(ValueError, match="logits must have shape"):
        TextSealWatermark(1).apply(
            scores,
            [[1]],
            WatermarkSampling([1.0], [1], [1.0], [0.0]),
        )


def test_watermark_sampling_requires_matching_row_counts() -> None:
    with pytest.raises(ValueError, match="matching row counts"):
        WatermarkSampling([1.0], [1, 2], [1.0], [0.0])
    with pytest.raises(ValueError, match="eligibility must match"):
        WatermarkSampling([1.0], [1], [1.0], [0.0], [True, False])


def test_watermark_sampling_freezes_caller_owned_settings() -> None:
    temperatures = [1.0]
    top_ks = [4]
    top_ps = [0.9]
    min_ps = [0.1]
    eligible = [True]
    sampling = WatermarkSampling(temperatures, top_ks, top_ps, min_ps, eligible)

    temperatures[0] = -1.0
    top_ks[0] = -1
    top_ps[0] = 2.0
    min_ps[0] = 2.0
    eligible[0] = False
    assert sampling.temperatures == (1.0,)
    assert sampling.top_ks == (4,)
    assert sampling.top_ps == (0.9,)
    assert sampling.min_ps == (0.1,)
    assert sampling.eligible == (True,)


def test_textseal_accepts_numpy_integer_top_k() -> None:
    scores = np.zeros((1, 4), dtype=np.float32)
    sampling = WatermarkSampling([1.0], [np.int64(2)], [1.0], [0.0])
    selected = TextSealWatermark(17).apply(
        scores,
        [[1]],
        sampling,
    )

    assert selected.sum() == 1


@pytest.mark.parametrize(
    ("temperatures", "top_ks", "top_ps", "min_ps", "eligible", "message"),
    [
        ([float("nan")], [1], [1.0], [0.0], None, "temperatures"),
        ([1.0], [True], [1.0], [0.0], None, "top_ks"),
        ([1.0], [1], [1.1], [0.0], None, "top_ps"),
        ([1.0], [1], [1.0], [-0.1], None, "min_ps"),
        ([1.0], [1], [1.0], [0.0], [1], "eligibility values"),
    ],
)
def test_watermark_sampling_validates_values(
    temperatures: list[float],
    top_ks: list[int],
    top_ps: list[float],
    min_ps: list[float],
    eligible: list[bool] | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        WatermarkSampling(temperatures, top_ks, top_ps, min_ps, eligible)


def test_textseal_freezes_caller_owned_sequence_settings() -> None:
    keys = [17, 23]
    keys_b = [19, 29]
    mixing = [0.25, 0.75]
    watermark = TextSealWatermark(keys, keys_b, mixing_probability=mixing)

    keys[0] = 99
    keys_b[0] = 99
    mixing[0] = 0.99
    assert watermark.key == (17, 23)
    assert watermark.key_b == (19, 29)
    assert watermark.mixing_probability == (0.25, 0.75)


@pytest.mark.parametrize(
    ("key_b", "mixing_probability"),
    [(None, 0.5), (2, None)],
    ids=["single-key-with-mixing", "dual-key-without-mixing"],
)
def test_textseal_rejects_inconsistent_key_configuration(
    key_b: int | None, mixing_probability: float | None
) -> None:
    with pytest.raises(ValueError):
        TextSealWatermark(1, key_b, mixing_probability)


@pytest.mark.parametrize(
    ("key", "key_b", "mixing_probability"),
    [
        ([1, 2], [3, 4, 5], [0.5, 0.5]),
        ([1, 2], [3, 4], [0.5]),
    ],
    ids=["key-sequences", "mixing-sequence"],
)
def test_textseal_rejects_mismatched_row_sequences(
    key: list[int], key_b: list[int], mixing_probability: list[float]
) -> None:
    with pytest.raises(ValueError, match="matching row counts"):
        TextSealWatermark(key, key_b, mixing_probability)


@pytest.mark.parametrize("context", [[2.5], [True], [-2], [2**32]])
def test_watermarks_reject_malformed_context_tokens(context: list[object]) -> None:
    scores = np.zeros((1, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="integer token IDs|unsigned 32 bits"):
        GumbelWatermark(1).apply(scores.copy(), [context])
    with pytest.raises(ValueError, match="integer token IDs|unsigned 32 bits"):
        textseal_context_hashes([context])


def test_watermarks_accept_the_minus_one_context_padding_sentinel() -> None:
    assert len(textseal_context_hashes([[-1]])) == 1
    GumbelWatermark(1).apply(np.zeros((1, 4), dtype=np.float32), [[-1]])
    TextSealWatermark(1).apply(
        np.zeros((1, 4), dtype=np.float32),
        [[-1]],
        WatermarkSampling([1.0], [0], [1.0], [0.0]),
    )
