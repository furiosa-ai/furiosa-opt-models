"""Keep the decoder output enum's public integer values stable."""

import pytest

import furiosa_opt_engine as engine


@pytest.mark.parametrize(
    ("name", "value"),
    [("TOKENS", 0), ("HIDDEN", 1), ("SCORES", 2), ("LOGITS", 3)],
)
def test_decoder_output_preserves_integer_values(name: str, value: int) -> None:
    output = getattr(engine.decoder.Output, name)
    assert int(output) == value
    assert output == value
    assert value == output
