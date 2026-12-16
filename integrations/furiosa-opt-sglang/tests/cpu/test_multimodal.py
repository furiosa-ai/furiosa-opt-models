import pytest

from furiosa_opt_sglang.multimodal import intersections

pytestmark = pytest.mark.cpu


@pytest.mark.feature("Qwen3-ASR transcription")
@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ((0, 3), [(2, 0, 2)]),
        ((2, 5), [(0, 0, 2)]),
        ((6, 9), [(0, 2, 4)]),
        ((9, 12), []),
    ],
    ids=["first-chunk", "split-span", "second-span", "after-audio"],
)
def test_audio_overrides_follow_scheduled_chunk(
    interval: tuple[int, int], expected: list[tuple[int, int, int]]
) -> None:
    """Each chunk selects only the encoded rows for its absolute audio placeholder positions."""
    assert intersections([(2, 3), (6, 7)], *interval) == expected


@pytest.mark.feature("Qwen3-ASR transcription")
@pytest.mark.parametrize(
    "spans",
    [[(-1, 2)], [(3, 2)], [(0, 1), (1, 2)]],
    ids=["negative", "reversed", "overlapping"],
)
def test_refuses_invalid_audio_placeholder_spans(spans: list[tuple[int, int]]) -> None:
    with pytest.raises(ValueError, match="invalid or overlapping"):
        intersections(spans, 0, 4)
