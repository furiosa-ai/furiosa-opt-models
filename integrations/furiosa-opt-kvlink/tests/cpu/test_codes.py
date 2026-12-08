"""The E4M3 codes a consumer reads from a producer whose cache holds codes."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from furiosa_opt_kvlink.consumer import e4m3  # noqa: E402


def test_codes_decode_to_their_values() -> None:
    values = e4m3()
    assert values.shape == (256,)
    # One, the largest magnitude, the smallest normal and the smallest subnormal, and a negative.
    assert values[0x38] == 1.0
    assert values[0x7E] == 448.0
    assert values[0x08] == 2.0**-6
    assert values[0x01] == 2.0**-9
    assert values[0xB8] == -1.0
    assert values[0x00] == 0.0 and values[0x80] == 0.0
    # Codes below the NaN pair rise with the code.
    assert bool((values[1:0x7F] > values[0:0x7E]).all())
