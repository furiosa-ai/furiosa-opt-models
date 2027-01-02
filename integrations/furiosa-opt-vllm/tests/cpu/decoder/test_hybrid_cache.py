"""The caches, tables and prompt chunks of a decoder with recurrent state."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models import ModelRegistry

import furiosa_opt_models as engine
from furiosa_opt_vllm.bindings import GATED_DELTA_ARCHITECTURES
from furiosa_opt_vllm.decoder.cache import GatedDelta, States, fit
from furiosa_opt_vllm.decoder.inputs import Step
from furiosa_opt_vllm.decoder.schedule import Scheduler
from furiosa_opt_vllm.platform import Platform

CACHES = [
    engine.decoder.cache.Spec.Paged([3, 7], 16, 16384),
    engine.decoder.cache.Spec.Recurrent([0, 1, 2, 4, 5, 6], 4096),
]


def test_registers_the_state_layout_of_gated_delta_checkpoints() -> None:
    """vLLM reads one chip's part of the state of each architecture."""
    Platform.pre_register_and_update()
    assert set(GATED_DELTA_ARCHITECTURES) <= set(ModelRegistry.get_supported_archs())
    text = {
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    }
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(to_dict=lambda: text)),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    assert GatedDelta.get_mamba_state_shape_from_config(config) == ((3, 4096), (16, 128, 128))
    assert GatedDelta.get_mamba_state_dtype_from_config(config) == (torch.bfloat16,) * 2


def test_fits_blocks_beside_the_states_of_running_requests() -> None:
    """Recurrent entries take their bytes once a running request, not once a block."""
    block, state = 2 * 16384, 6 * 4096
    assert fit(CACHES, 10 * block + 4 * state, states=4) == 10
    assert fit(CACHES, state, states=4) == 0


def test_holds_one_state_a_request_and_none_at_entry_zero() -> None:
    """A request keeps its entry until it is released, and entry 0 pads the engine's launches."""
    states = States(2)
    first, second = states.of("a"), states.of("b")
    assert {first, second} == {1, 2}
    assert states.count == 3
    assert states.of("a") == first
    states.release("a")
    states.release("a")
    assert states.of("c") == first


def test_reads_a_state_once_a_token_wrote_it() -> None:
    table = engine.decoder.cache.Table
    decoder = SimpleNamespace(model=SimpleNamespace(spec=SimpleNamespace(cache=CACHES)))
    step = SimpleNamespace(decoder=decoder, state=SimpleNamespace(states=States(2)))
    for past, read in ((0, None), (16, 2)):
        request = SimpleNamespace(req_id="a", block_ids=([8, 2],), num_computed_tokens=past)
        assert Step._tables(step, request) == [
            table.Paged([8, 2]),
            table.Recurrent([2], read=read),
        ]


@pytest.mark.parametrize(
    ("left", "granted", "chunk"),
    [(1500, 1024, 1024), (1500, 1000, 0), (476, 476, 476), (476, 300, 0), (0, 1, 1)],
)
def test_leaves_a_chunk_the_budget_cuts_to_a_later_step(
    left: int, granted: int, chunk: int
) -> None:
    """A decoding request, which has no known token left, keeps its row."""
    scheduler = SimpleNamespace(
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=1024),
        max_num_scheduled_tokens=2048,
    )
    request = SimpleNamespace(num_tokens=left, num_computed_tokens=0)
    assert Scheduler._mamba_block_aligned_split(scheduler, request, granted) == chunk
