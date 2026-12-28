import pytest


@pytest.fixture(autouse=True)
def scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts without vocabulary scores: the platform records a served model's in the
    environment, which would outlive the test that configured it."""
    # SGLang loads the plugin's platform module itself, before anything else may.
    from furiosa_opt_sglang.platform import SCORES

    monkeypatch.setenv(SCORES, "0")
