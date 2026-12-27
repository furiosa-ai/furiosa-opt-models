"""Shared H3 metadata normalization, independent of a serving framework."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

import furiosa_opt_models as engine
from furiosa_opt_models.diffusion.minimax_h3 import inputs as h3_inputs
from furiosa_opt_models.diffusion.minimax_h3 import transformer_inputs

_NATIVE_TENSOR = engine.Tensor


@pytest.fixture(autouse=True)
def owned_prompt_import(monkeypatch: pytest.MonkeyPatch) -> None:
    # NumPy cannot export BF16. Supply an owned native prompt at this unit boundary;
    # media and position operands still use the real native DLPack conversion.
    def from_dlpack(value: object) -> object:
        if isinstance(value, _NATIVE_TENSOR):
            return value
        return _NATIVE_TENSOR.from_dlpack(value)

    monkeypatch.setattr(engine, "Tensor", SimpleNamespace(from_dlpack=from_dlpack))


def _prompt(fill: float) -> object:
    return _NATIVE_TENSOR([[fill] * 5120], dtype="bfloat16")


@pytest.fixture
def transformer_kwargs() -> dict[str, object]:
    def rows(values: list[int]) -> dict[str, np.ndarray]:
        return {"position_ids": np.array(values, dtype=np.int64)}

    return {
        "x": np.arange(1, 385, dtype=np.float32).reshape(1, 4, 96),
        "audio_x": -np.arange(1, 129, dtype=np.float32).reshape(1, 4, 32),
        "img_position_ids": np.arange(12, dtype=np.float64).reshape(1, 3, 4).transpose(0, 2, 1),
        "prompt_embeds": _prompt(1.0),
        "unique_timesteps": np.array([0.25, 0.75], dtype=np.float32),
        "inverse_indices": np.array([1, 0, 0, 1], dtype=np.int64),
        "token_tags": np.array([0, 2, 1, 0], dtype=np.int64),
        "update_mask": np.array([False], dtype=np.bool_),
        "img_pos_info": rows([0]),
        "audio_pos_info": rows([1]),
        "text_pos_info": rows([2]),
        "img_pos_for_infer_output_info": rows([0]),
        "packed_seq_params": {
            "num_requests": 1,
            "cu_seqlens_q": np.array([0, 3, 4], dtype=np.int32),
            "max_seqlen_q": 3,
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": np.array([0, 1, 1], dtype=np.int32),
            "max_seqlen_q": 1,
        },
        "video_token_layout": {"video_spans": [], "latent_grid": (37, 24, 42), "prefix_len": 0},
    }


def _engine_transformer_inputs() -> dict[str, object]:
    return {
        "x": np.zeros((1, 4, 96), dtype=np.float32),
        "audio_x": np.zeros((1, 4, 32), dtype=np.float32),
        "img_position_ids": np.zeros((1, 4, 3), dtype=np.float64),
        "unique_timesteps": np.array([1.0, 2.0], dtype=np.float32),
        "inverse_indices": np.array([0, 0, 1, 1], dtype=np.int64),
        "update_mask": np.ones((1,), dtype=np.bool_),
        "token_tags": np.array([1, 0, 2, 0], dtype=np.int64),
        "prompt_embeds": _prompt(0.0),
        "img_pos_info": {"position_ids": np.array([1], dtype=np.int64)},
        "audio_pos_info": {"position_ids": np.array([2], dtype=np.int64)},
        "text_pos_info": {"position_ids": np.array([0], dtype=np.int64)},
        "img_pos_for_infer_output_info": {"position_ids": np.array([1], dtype=np.int64)},
        "packed_seq_params": {
            "num_requests": 1,
            "cu_seqlens_q": np.array([0, 3, 4], dtype=np.int32),
            "max_seqlen_q": 3,
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": np.array([0, 1, 1], dtype=np.int32),
            "max_seqlen_q": 1,
        },
        "video_token_layout": {
            "video_spans": [],
            "latent_grid": (37, 24, 42),
            "prefix_len": 1,
        },
    }


def test_transformer_converts_omni_metadata_to_typed_operands(
    transformer_kwargs: dict[str, object],
) -> None:
    inputs = transformer_inputs(**transformer_kwargs)
    assert inputs["times"] == (0.75, 0.25)
    assert inputs["bounds"] == [0, 3, 4]
    assert (inputs["video_rows"], inputs["audio_rows"], inputs["text_rows"]) == ([0], [1], [2])
    assert inputs["selected_video"] == [0]
    assert inputs["video_mask"] == [False]
    assert inputs["audio_mask"] == [True]
    assert inputs["prompt"].dtype == "bfloat16"
    assert inputs["video"].shape == [4, 96]
    assert inputs["audio"].shape == [4, 32]
    np.testing.assert_array_equal(
        inputs["video"].numpy(), cast(np.ndarray, transformer_kwargs["x"])[0]
    )
    np.testing.assert_array_equal(
        inputs["audio"].numpy(), cast(np.ndarray, transformer_kwargs["audio_x"])[0]
    )
    assert inputs["positions"].numpy().tolist() == [
        [0.0, 4.0, 8.0],
        [1.0, 5.0, 9.0],
        [2.0, 6.0, 10.0],
        [3.0, 7.0, 11.0],
    ]
    transformer_kwargs["update_audio_mask"] = np.array([False], dtype=np.bool_)
    assert transformer_inputs(**transformer_kwargs)["audio_mask"] == [False]
    transformer_kwargs["skip_mask_out_condition"] = True
    overridden = transformer_inputs(**transformer_kwargs)
    assert (overridden["video_mask"], overridden["audio_mask"]) == ([True], [True])


def test_transformer_refuses_invalid_omni_metadata(transformer_kwargs: dict[str, object]) -> None:
    for change, message in [
        ({"x": np.zeros((1, 4, 95), dtype=np.float32)}, "x and audio_x must be"),
        ({"audio_x": np.zeros((1, 4, 31), dtype=np.float32)}, "x and audio_x must be"),
        ({"inverse_indices": np.array([2, 0, 0, 1])}, "inverse_indices must select finite"),
        ({"token_tags": np.array([2, 2, 1, 0])}, "requires video/audio tags"),
        ({"update_mask": np.zeros(2, dtype=np.bool_)}, "update mask must cover selected rows"),
        ({"rope_table": object()}, "prepared rope_table is unsupported"),
        (
            {"video_token_layout": {"video_spans": [{}, {}]}},
            "reference video spans are unsupported",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            _ = transformer_inputs(**(transformer_kwargs | change))


def test_engine_transformer_normalizer_owns_shared_h3_semantics() -> None:
    inputs = transformer_inputs(**_engine_transformer_inputs())
    assert inputs["times"] == (1.0, 2.0)
    assert inputs["text_rows"] == [0]
    assert inputs["audio_rows"] == [2]
    assert inputs["video_rows"] == [1]
    assert inputs["selected_video"] == [1]
    assert inputs["video_mask"] == [True]
    assert inputs["audio_mask"] == [True]

    without_request_count = _engine_transformer_inputs()
    packed = cast(dict[str, object], without_request_count["packed_seq_params"])
    packed.pop("num_requests")
    assert transformer_inputs(**without_request_count)["bounds"] == [0, 3, 4]

    class CorruptRequestCount:
        @property
        def num_requests(self) -> int:
            raise TypeError("corrupt metadata")

    corrupt = _engine_transformer_inputs()
    corrupt["packed_seq_params"] = CorruptRequestCount()
    with pytest.raises(TypeError, match="corrupt metadata"):
        transformer_inputs(**corrupt)

    invalid = _engine_transformer_inputs()
    invalid["token_tags"] = np.array([1, 0, 0, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="video/audio tags 0/2"):
        _ = transformer_inputs(**invalid)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda params: params.update(num_requests=2), "one request per call"),
        (
            lambda params: params.update(cu_seqlens_q=np.array([0, 3], dtype=np.int32)),
            "packed bounds",
        ),
        (
            lambda params: params.update(cu_seqlens_q=np.array([0, 2, 4], dtype=np.int32)),
            "packed bounds",
        ),
        (lambda params: params.update(max_seqlen_q=4), "max_seqlen_q"),
    ],
)
def test_engine_transformer_normalizer_checks_packed_request_metadata(
    mutate: Callable[[dict[str, object]], None], message: str
) -> None:
    invalid = _engine_transformer_inputs()
    packed = cast(dict[str, object], invalid["packed_seq_params"])
    invalid["packed_seq_params"] = packed
    mutate(packed)
    with pytest.raises(ValueError, match=message):
        transformer_inputs(**invalid)


def test_engine_transformer_normalizer_checks_mask_cardinality_before_override() -> None:
    invalid = _engine_transformer_inputs()
    invalid["update_mask"] = np.ones((2,), dtype=np.bool_)
    invalid["skip_mask_out_condition"] = True
    with pytest.raises(ValueError, match="update mask must cover selected rows"):
        transformer_inputs(**invalid)

    invalid = _engine_transformer_inputs()
    invalid["update_audio_mask"] = np.ones((2,), dtype=np.bool_)
    with pytest.raises(ValueError, match="update mask must cover selected rows"):
        transformer_inputs(**invalid)


def _metadata(**changes: object) -> h3_inputs.Metadata:
    metadata: dict[str, object] = {
        "sequence": 4,
        "text_rows": [0],
        "audio_rows": [1],
        "video_rows": [2, 3],
        "selected_video": [2],
        "bounds": [0, 4, 4],
        "max_seqlen_q": 4,
        "requests": 1,
        "refiner_bounds": [0, 1, 1],
        "refiner_max_seqlen_q": 1,
        "unique_timesteps": [0.25, 0.75],
        "inverse_indices": [0, 1, 0, 0],
        "token_tags": [1, 2, 0, 0],
        "video_update_mask": [True],
        "audio_update_mask": None,
        "skip_mask_out_condition": False,
        "video_layout": None,
        "has_rope_table": False,
    }
    return cast(h3_inputs.Metadata, cast(object, metadata | changes))


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"requests": 2}, "transformer accepts one request per call"),
        ({"audio_rows": []}, "video and audio row lists must be nonempty"),
        (
            {"bounds": [0, 3, 4]},
            "packed bounds: actual [0, 3, 4], expected [0, 4, 4] for one request",
        ),
        (
            {"sequence": 2, "bounds": [0, 4, 2]},
            "packed bounds: live rows 4 exceed upstream sequence 2",
        ),
        ({"max_seqlen_q": 3}, "packed max_seqlen_q must equal the live row count"),
        ({"refiner_bounds": [0, 1, 2]}, "refiner bounds must describe the single prompt"),
        ({"token_tags": [1, 2, 0]}, "inverse_indices and token_tags must cover S rows"),
        (
            {"unique_timesteps": [0.25, float("inf")]},
            "inverse_indices must select finite unique_timesteps",
        ),
        ({"text_rows": [4]}, "modality position_ids must index the upstream sequence"),
        # A row past the sequence, and a sequence row of another modality.
        ({"selected_video": [4]}, "selected video output must index valid video rows"),
        ({"selected_video": [0]}, "selected video output must index valid video rows"),
        (
            {"video_layout": ([37, 24, 42], 3, 0)},
            "video layout must describe 1344x768, 124 frames with no reference spans",
        ),
    ],
)
def test_normalizer_states_each_refusal(changes: dict[str, object], reason: str) -> None:
    with pytest.raises(ValueError) as refused:
        _ = h3_inputs.normalize_metadata(_metadata(**changes))
    assert str(refused.value) == reason


def test_normalizer_refuses_missing_and_mistyped_fields() -> None:
    missing = dict(_metadata())
    del missing["bounds"]
    with pytest.raises(ValueError, match="missing bounds"):
        _ = h3_inputs.normalize_metadata(cast(h3_inputs.Metadata, cast(object, missing)))
    with pytest.raises(TypeError, match="skip_mask_out_condition must be a boolean"):
        _ = h3_inputs.normalize_metadata(_metadata(skip_mask_out_condition=1))


def test_normalizer_keeps_selection_order_and_repeats() -> None:
    selected = [3, 2, 3]
    normalized = h3_inputs.normalize_metadata(
        _metadata(selected_video=selected, video_update_mask=[True] * 3)
    )
    assert normalized["selected_video"] == selected
    assert normalized["video_mask"] == [True, True, True]
