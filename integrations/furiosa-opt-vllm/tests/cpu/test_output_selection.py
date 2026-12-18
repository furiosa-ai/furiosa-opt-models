from types import SimpleNamespace

import pytest

from furiosa_opt_engine.frontend import prefer_logits


@pytest.mark.parametrize("failure", [NotImplementedError, ValueError])
def test_logits_selection_falls_back_only_for_unregistered_output(failure: type[Exception]) -> None:
    """An invalid checkpoint remains a refusal rather than a silent token-mode fallback."""

    def parse(_checkpoint: object) -> None:
        raise failure(
            "output unavailable" if failure is NotImplementedError else "invalid checkpoint"
        )

    candidate = SimpleNamespace(parse=parse)
    options = SimpleNamespace(output=lambda _output: candidate)
    if failure is NotImplementedError:
        assert prefer_logits(options, object()) is options
    else:
        with pytest.raises(ValueError, match="invalid checkpoint"):
            prefer_logits(options, object())
