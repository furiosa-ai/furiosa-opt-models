import inspect
from array import array

import pytest
import torch
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams

from furiosa_opt_sglang.decoder.inputs import Inputs
from furiosa_opt_sglang.decoder.weights import Module


@pytest.mark.parametrize(
    ("mode", "lengths", "cached"),
    [(ForwardMode.EXTEND, [2], 1), (ForwardMode.DECODE, None, 2)],
    ids=["prompt", "decode"],
)
def test_reads_the_appended_tokens(
    mode: ForwardMode, lengths: list[int] | None, cached: int
) -> None:
    """A prompt step appends each request's scheduled tokens, a decode step one, after the cached
    ones."""
    batch = ScheduleBatch(
        reqs=[Req("request", "", array("q", [3, 4, 5]), SamplingParams())],
        forward_mode=mode,
        input_ids=torch.tensor([4, 5][-(lengths or [1])[0] :]),
        seq_lens=torch.tensor([3]),
        extend_lens=lengths,
    )

    assert Inputs.scheduled(batch) == Inputs(((4, 5)[-(lengths or [1])[0] :],), (cached,))


@pytest.mark.parametrize(
    ("lengths", "totals"),
    [([1], [1]), ([2, 0], [2, 1]), ([2], [1]), ([1, 1], [2])],
    ids=["tokens-left", "empty", "past-the-sequence", "unpaired"],
)
def test_refuses_counts_that_do_not_partition_the_tokens(
    lengths: list[int], totals: list[int]
) -> None:
    """Scheduled lengths split the flat token buffer exactly, each within its sequence."""
    with pytest.raises(ValueError, match="partition 2 tokens"):
        _ = Inputs.parse([4, 5], lengths, totals)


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


def test_model_forward_is_inspectable() -> None:
    """SGLang derives pipeline proxy support from the runner model's forward parameters."""
    assert "pp_proxy_tensors" not in inspect.signature(Module.forward).parameters
