import pytest

from furiosa_opt_vllm.platform import SCORES


@pytest.fixture(autouse=True)
def scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts without vocabulary scores: the platform records a served model's in the
    environment, which would outlive the test that configured it."""
    monkeypatch.setenv(SCORES, "0")
