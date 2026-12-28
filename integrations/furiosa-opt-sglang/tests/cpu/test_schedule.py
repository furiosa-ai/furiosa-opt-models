from __future__ import annotations

from array import array
from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams

from furiosa_opt_sglang.generation import parse
from furiosa_opt_sglang.generation.scores import Rows, every

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from furiosa_opt_sglang.generation.scores import Calls


def test_copies_scheduled_generation() -> None:
    """Scheduler mutation cannot change a parsed generation step's inputs."""
    batch = ScheduleBatch(
        reqs=[Req("request", "", array("q", [3, 4, 5, 6]), SamplingParams())],
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.tensor([4, 5]),
        seq_lens=torch.tensor([3]),
        extend_lens=[2],
    )

    inputs = parse(batch)
    _ = batch.input_ids.fill_(0)
    _ = batch.seq_lens.fill_(0)
    batch.extend_lens[0] = 1

    assert inputs.tokens == ((4, 5),)
    assert inputs.cached == (1,)


class Output:
    """One engine call's kept rows' scores, which end in the compiled vocabulary's padding."""

    def __init__(self, rows: list[int]) -> None:
        self.scores = np.array([[row, -row, -1e30] for row in rows], np.float32).reshape(-1, 3)

    def to_host(self) -> Output:
        return self

    def numpy(self) -> NDArray[np.float32]:
        return self.scores


def test_reads_scores_call_by_call() -> None:
    """Rows wanted across engine calls come from the calls that keep them, without the padding, and
    a call that keeps none, or that nothing reads, still runs."""
    ran: list[int] = []

    def calls() -> Iterator[tuple[list[tuple[int, int]], Output]]:
        # Two requests of 3 and 4 rows, over calls of 2 rows, the second of which keeps none.
        for call, kept in enumerate(([(0, 0), (0, 1)], [], [(1, 0), (1, 1)], [(1, 2), (1, 3)])):
            ran.append(call)
            yield kept, Output([3 * i + offset for i, offset in kept])

    rows = Rows(cast("Calls", calls()), [3, 4], 2)
    assert rows.read([1, 4]).tolist() == [[1, -1], [4, -4]]
    assert ran == [0, 1, 2]
    rows.finish()
    assert ran == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("starts", "lengths", "expected"),
    [([1, 3], [2, 3], False), ([1, 0], [2, 1], False), ([0, 3], [2, 3], True)],
    ids=["last-or-none", "one-row", "prompt"],
)
def test_scores_every_row_only_for_prompt_logprobs(
    starts: list[int], lengths: list[int], *, expected: bool
) -> None:
    """Logprobs of generated tokens alone leave the prompt's rows unscored."""
    assert every(starts, lengths) is expected


def test_sampling_state_is_classified_for_device_selection() -> None:
    """Every field of SGLang's sampling state either leaves a greedy step's argmax unchanged or is
    one the device selection checks, so a new field forces a decision."""
    from dataclasses import fields

    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    checked = {
        "is_all_greedy",
        "grammars",
        "logit_bias",
        "acc_additive_penalties",
        "acc_scaling_penalties",
        "sampling_mask_batch_indices",
        "has_custom_logit_processor",
        "has_watermark_candidates",
    }
    neutral = {
        # Sampling parameters that a greedy step does not read.
        "temperatures",
        "top_ps",
        "top_ks",
        "min_ps",
        "is_any_greedy",
        "need_top_p_sampling",
        "need_top_k_sampling",
        "need_min_p_sampling",
        "sampling_seed",
        "rids_int",
        "bootstrap_room_ids_int",
        "npu_top_k_top_p_eligible",
        "max_top_k",
        # State derived from a checked field.
        "grammar_mask",
        "penalizer_orchestrator",
        "custom_params",
        "custom_logit_processor",
        "return_sampling_masks",
        "return_sampling_support_logprobs",
        "sampling_support_logprobs_capture_indices",
        "sampling_mask_top_ks",
        "watermark_keys",
        "watermark_context_windows",
        "watermark_enabled",
        "watermark_candidates_host",
        # Shape and placement.
        "vocab_size",
        "device",
    }
    assert {field.name for field in fields(SamplingBatchInfo)} == checked | neutral
