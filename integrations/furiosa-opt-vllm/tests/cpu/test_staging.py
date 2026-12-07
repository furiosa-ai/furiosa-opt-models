import pytest

from furiosa_opt_vllm._staging import (
    DEFAULT_STAGING_BUFFER_SIZE_MB,
    staging_budget_bytes,
)


@pytest.mark.parametrize("size_mb", [None, 0, -1, True, 1.5, "1024"])
def test_staging_budget_requires_positive_integer_megabytes(size_mb: object) -> None:
    with pytest.raises(ValueError, match="staging_buffer_size_mb"):
        staging_budget_bytes(size_mb)


def test_staging_budget_converts_mebibytes_to_bytes() -> None:
    assert staging_budget_bytes(DEFAULT_STAGING_BUFFER_SIZE_MB) == 1024**3
