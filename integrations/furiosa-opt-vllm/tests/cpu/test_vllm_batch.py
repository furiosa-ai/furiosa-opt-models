"""vLLM sequence metadata local to the adapter."""

import pytest

from furiosa_opt_vllm.batch import Row

pytestmark = pytest.mark.cpu


def test_row_marks_the_last_input_in_a_sequence_chunk() -> None:
    row = Row("request-1", 17, True)
    assert row.sequence == "request-1"
    assert row.position == 17
    assert row.last_in_sequence_chunk
