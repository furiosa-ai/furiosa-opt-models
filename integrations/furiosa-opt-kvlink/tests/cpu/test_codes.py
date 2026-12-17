"""The E4M3 codes a consumer reads from a producer whose cache holds codes."""

import pytest

torch = pytest.importorskip("torch")

from furiosa_opt_kvlink import codes  # noqa: E402


def test_codes_decode_to_their_values() -> None:
    values = codes.values()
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


def test_values_encode_to_the_nearest_code() -> None:
    values = codes.values()
    magnitudes = values[:127]
    # Every code's own value encodes to the code; the zeros and the NaN pair aside.
    own = torch.tensor([code for code in range(256) if code & 0x7F not in (0, 0x7F)])
    assert codes.encode(values[own], magnitudes).tolist() == own.tolist()
    # Saturation, the sign, and a tie between 1 (even) and 1.125 (odd), then 1.125 and 1.25.
    rows = torch.tensor([1e6, -1e6, 1.0625, 1.1875, -0.0, float("nan")])
    assert codes.encode(rows, magnitudes).tolist()[:4] == [0x7E, 0xFE, 0x38, 0x3A]
    assert codes.encode(rows, magnitudes).tolist()[4:] == [0x00, 0x00]
