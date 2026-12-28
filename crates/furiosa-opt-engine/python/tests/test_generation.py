"""The engine's watermark strategies preserve row and vocabulary boundaries."""

import numpy as np
import pytest

import furiosa_opt_engine as engine
import furiosa_opt_engine.generation as generation
from furiosa_opt_engine.generation import DualKeyGumbelWatermark, GumbelWatermark


def test_generation_is_exposed_as_a_package_module() -> None:
    assert engine.generation is generation
    assert "generation" in engine.__all__
    assert "GumbelWatermark" not in engine.__all__
    assert not hasattr(engine, "GumbelWatermark")


def test_gumbel_watermark_is_stable_per_context_and_respects_constraints() -> None:
    watermark = GumbelWatermark(0x12345678, context_width=2)
    scores = np.zeros((1, 8), dtype=np.float32)
    allowed = np.array([[True, True, False, True, True, True, True, True]])

    first = np.where(allowed, scores, np.float32(-np.inf))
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


@pytest.mark.parametrize("context", [[2.5], [True], [-2], [2**32]])
def test_watermarks_reject_malformed_context_tokens(context: list[object]) -> None:
    scores = np.zeros((1, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="integer token IDs|unsigned 32 bits"):
        GumbelWatermark(1).apply(scores.copy(), [context])


def test_watermarks_accept_the_minus_one_context_padding_sentinel() -> None:
    GumbelWatermark(1).apply(np.zeros((1, 4), dtype=np.float32), [[-1]])
