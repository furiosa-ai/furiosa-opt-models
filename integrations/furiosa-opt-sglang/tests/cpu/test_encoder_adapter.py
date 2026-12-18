"""Gemma 4's host processor outputs normalized into SGLang encoder items."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sglang.srt.managers.schedule_batch import Modality
from sglang.srt.multimodal.encoder_preprocessing import get_encoder_preprocessed_items

from furiosa_opt_sglang.encoder import preprocess_media
from furiosa_opt_sglang.encoder_adapter import PreprocessResult
from furiosa_opt_sglang.encoder_adapters.positioned_encoder import _audio_rows, _vision_rows


class Processor:
    model_type = "gemma4_unified"

    def __init__(self, *, image: object, video: object, audio: object) -> None:
        self.outputs = {
            Modality.IMAGE: image,
            Modality.VIDEO: video,
            Modality.AUDIO: audio,
        }
        self.video_processor = self._process_video
        self.audio_processor = SimpleNamespace(feature_extractor=self._extract_audio)
        self.preproc_executor = None

    async def _process_image_items(
        self, _items: object, _model_preprocessor: object
    ) -> dict[str, object]:
        return self.outputs[Modality.IMAGE]

    async def _flatten_and_load_data_by_modality(
        self, _items: object, _modality: Modality
    ) -> list[object]:
        return []

    def _process_video(self, *, videos: object, do_sample_frames: bool) -> dict[str, object]:
        assert videos == []
        assert not do_sample_frames
        return self.outputs[Modality.VIDEO]

    def _extract_audio(self, audios: object, **_config: object) -> dict[str, object]:
        assert audios == []
        return self.outputs[Modality.AUDIO]

    async def _process_audio_items(
        self, _items: object, model_preprocessor: object
    ) -> dict[str, object]:
        assert callable(model_preprocessor)
        return model_preprocessor([], Modality.AUDIO, {})


@pytest.fixture
def processor() -> Processor:
    return Processor(
        image={
            "pixel_values": torch.arange(24).reshape(2, 4, 3),
            "image_position_ids": torch.tensor(
                [[[0, 0], [0, 1], [-1, -1], [-1, -1]], [[1, 0], [1, 1], [1, 2], [-1, -1]]]
            ),
        },
        video={
            "pixel_values_videos": torch.arange(24).reshape(2, 2, 2, 3),
            "video_position_ids": torch.tensor(
                [
                    [[[0, 0], [-1, -1]], [[1, 0], [1, 1]]],
                    [[[0, 0], [0, 1]], [[1, 0], [1, 1]]],
                ]
            ),
        },
        audio={
            "input_features": torch.arange(24).reshape(2, 4, 3),
            "feature_attention_mask": torch.tensor(
                [[True, True, True, False], [True, True, False, False]]
            ),
            "audio_feature_lens_raw": torch.tensor([3, 2]),
        },
    )


def preprocess(processor: Processor, modality: Modality) -> object:
    async def unused_original(*_args: object) -> PreprocessResult:
        raise AssertionError("Gemma 4 uses its registered host preprocessor")

    return asyncio.run(preprocess_media(unused_original, processor, [], modality))


def test_image_processor_batches_become_one_rowwise_item_per_image(processor: Processor) -> None:
    """Gemma 4 emits [images, patches, width] tensors without image_grid_thw."""
    result = preprocess(processor, Modality.IMAGE)

    items = get_encoder_preprocessed_items(result.mm_inputs)
    assert items is not None
    assert [tuple(item.feature.shape) for item in items] == [(4, 3), (4, 3)]
    assert [tuple(item.image_position_ids.shape) for item in items] == [(4, 2), (4, 2)]
    assert result.mm_inputs["image_grid_thw"].tolist() == [[1, 1, 4], [1, 1, 4]]
    assert result.grid_thw.tolist() == [[1, 1, 2], [1, 1, 3]]
    assert result.token_counts == [2, 3]
    rows, positions = _vision_rows(items[0].feature, items[0].image_position_ids, width=3)
    assert rows.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert positions.tolist() == [[0, 0], [0, 1]]


def test_video_processor_batch_preserves_each_video_and_frame(processor: Processor) -> None:
    """Gemma 4 emits [videos, frames, patches, width] with matching position IDs."""
    result = preprocess(processor, Modality.VIDEO)

    items = get_encoder_preprocessed_items(result.mm_inputs)
    assert items is not None
    assert [tuple(item.feature.shape) for item in items] == [(4, 3), (4, 3)]
    assert [tuple(item.video_position_ids.shape) for item in items] == [(4, 2), (4, 2)]
    assert items[0].feature.tolist() == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
    ]
    assert items[1].feature.tolist() == [
        [12, 13, 14],
        [15, 16, 17],
        [18, 19, 20],
        [21, 22, 23],
    ]
    assert items[0].video_position_ids.tolist() == [
        [0, 0],
        [-1, -1],
        [1, 0],
        [1, 1],
    ]
    assert items[1].video_position_ids.tolist() == [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
    rows, positions = _vision_rows(items[0].feature, items[0].video_position_ids, width=3)
    assert rows.tolist() == [[0, 1, 2], [6, 7, 8], [9, 10, 11]]
    assert positions.tolist() == [[0, 0], [1, 0], [1, 1]]
    assert result.mm_inputs["video_grid_thw"].tolist() == [[2, 1, 2], [2, 1, 2]]
    assert result.grid_thw.tolist() == [[1, 1, 3], [1, 1, 4]]
    assert result.token_counts == [3, 4]


@pytest.mark.parametrize("frame_counts", [(32,), (2, 3)])
def test_flattened_video_frames_preserve_item_boundaries_and_padding(
    processor: Processor, frame_counts: tuple[int, ...]
) -> None:
    """Transformers' concatenated frames retain each video's rows, positions and valid count."""
    frames, patches, width = sum(frame_counts), 70, 3
    features = torch.arange(frames * patches * width).reshape(frames, patches, width)
    positions = torch.stack(
        (torch.zeros(frames, patches, dtype=torch.long), torch.arange(patches).expand(frames, -1)),
        dim=-1,
    )
    positions[:, -1] = -1
    processor.outputs[Modality.VIDEO] = {
        "pixel_values_videos": features,
        "video_position_ids": positions,
        "num_frames_per_video": torch.tensor(frame_counts),
    }

    result = preprocess(processor, Modality.VIDEO)

    items = get_encoder_preprocessed_items(result.mm_inputs)
    assert items is not None
    assert len(items) == len(frame_counts)
    start = 0
    for item, count in zip(items, frame_counts, strict=True):
        expected_rows = features[start : start + count].reshape(-1, width)
        expected_positions = positions[start : start + count].reshape(-1, 2)
        assert torch.equal(item.feature, expected_rows)
        assert torch.equal(item.video_position_ids, expected_positions)
        rows, xy = _vision_rows(item.feature, item.video_position_ids, width)
        valid = (expected_positions != -1).any(dim=-1)
        assert torch.equal(rows, expected_rows[valid])
        assert torch.equal(xy, expected_positions[valid])
        start += count
    assert result.mm_inputs["video_grid_thw"].tolist() == [
        [count, 1, patches] for count in frame_counts
    ]
    assert result.grid_thw.tolist() == [[1, 1, count * (patches - 1)] for count in frame_counts]
    assert result.token_counts == [count * (patches - 1) for count in frame_counts]


@pytest.mark.parametrize("counts", [None, [], [0, 4], [-1, 5], [3], [[2, 2]], [1.5, 2.5], [True]])
def test_flattened_video_rejects_invalid_frame_partitions(
    processor: Processor, counts: object
) -> None:
    processor.outputs[Modality.VIDEO] = {
        "pixel_values_videos": torch.zeros(4, 2, 3),
        "video_position_ids": torch.zeros(4, 2, 2),
    }
    if counts is not None:
        processor.outputs[Modality.VIDEO]["num_frames_per_video"] = counts
    with pytest.raises(ValueError, match="num_frames_per_video"):
        preprocess(processor, Modality.VIDEO)


@pytest.mark.parametrize("mask_name", ["feature_attention_mask", "input_features_mask"])
def test_audio_masks_trim_token_counts(processor: Processor, mask_name: str) -> None:
    """Gemma 4 audio uses batched features, a valid-frame mask, and raw lengths."""
    audio = processor.outputs[Modality.AUDIO]
    assert isinstance(audio, dict)
    audio[mask_name] = audio.pop("feature_attention_mask")
    result = preprocess(processor, Modality.AUDIO)

    items = get_encoder_preprocessed_items(result.mm_inputs)
    assert items is not None
    assert [tuple(item.feature.shape) for item in items] == [(4, 3), (4, 3)]
    assert [item.audio_feature_lens_raw.tolist() for item in items] == [[3], [2]]
    assert result.token_counts == [3, 2]
    assert _audio_rows(items[0].feature, items[0].feature_attention_mask, width=3).tolist() == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
    ]
    assert _audio_rows(items[1].feature, items[1].feature_attention_mask, width=3).tolist() == [
        [12, 13, 14],
        [15, 16, 17],
    ]


def test_audio_epd_uses_native_mask_through_sglang_loader() -> None:
    """The real generic loader must bypass its attention_mask read for Gemma waveform frames."""
    import warnings

    from furiosa_opt_sglang.encoder_adapters.positioned_encoder import PositionedEncoderAdapter

    # The generic loader imports unrelated DeepSeek classes using SGLang's deprecated base.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                r"^MultiPlatformOp is deprecated; subclass "
                r"sglang\.kernels\.fused_op\.BaseFusedOp instead \(RFC #29630\)\.$"
            ),
            category=DeprecationWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"^Triton is not supported on current platform, roll back to CPU\.$",
            category=UserWarning,
        )
        from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor

    audios = [np.arange(640, dtype=np.float32), np.arange(1280, dtype=np.float32)]
    features = torch.arange(2 * 4 * 640).reshape(2, 4, 640)
    mask = torch.tensor([[True, False, True, False], [True, True, False, False]])

    def extract(loaded: object, **config: object) -> dict[str, object]:
        assert loaded is audios
        assert config == {"padding": True, "return_attention_mask": True}
        return {"input_features": features, "input_features_mask": mask}

    class Preprocessor:
        model_type = "gemma4_unified"
        audio_processor = SimpleNamespace(feature_extractor=extract)
        vision_config = {"audio": {"padding": True, "return_attention_mask": True}}
        preproc_executor = None
        _process_audio_items = EncoderPreprocessor._process_audio_items

        async def _flatten_and_load_audios(self, _items: object) -> list[np.ndarray]:
            return audios

    result = asyncio.run(
        PositionedEncoderAdapter().preprocess_encoder_items(Preprocessor(), [], Modality.AUDIO)
    )

    assert result is not None
    items = get_encoder_preprocessed_items(result.mm_inputs)
    assert items is not None
    assert len(items) == 2
    assert torch.equal(result.mm_inputs["input_features_mask"], mask)
    assert result.token_counts == [2, 2]
    assert result.grid_thw.tolist() == [2, 2]
    assert result.mm_inputs["audio_feature_lens_raw"].tolist() == [2, 2]
    for index, item in enumerate(items):
        assert torch.equal(item.feature, features[index])
        assert torch.equal(item.feature_attention_mask, mask[index])
        assert torch.equal(
            _audio_rows(item.feature, item.feature_attention_mask, 640),
            features[index][mask[index]],
        )


def test_video_rejects_positions_that_do_not_match_patches(processor: Processor) -> None:
    processor.outputs[Modality.VIDEO]["video_position_ids"] = torch.zeros((2, 2, 3, 2))
    with pytest.raises(ValueError, match="video processor"):
        preprocess(processor, Modality.VIDEO)


def test_encoder_adapter_preprocesses_video_with_sglang_gemma_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encoder preprocessing samples SGLang video decoders by Gemma's frame policy."""
    from sglang.srt.utils import video_decoder

    from furiosa_opt_sglang.encoder_adapters.positioned_encoder import PositionedEncoderAdapter

    class VideoDecoder:
        def __init__(self) -> None:
            self.indices: list[int] = []
            self.closed = False

        def __len__(self) -> int:
            return 5

        def get_frames_at(self, indices: list[int]) -> np.ndarray:
            self.indices = indices
            return np.asarray(indices, dtype=np.uint8).reshape(-1, 1, 1, 1).repeat(3, axis=-1)

        def close(self) -> None:
            self.closed = True

    class VideoProcessor:
        num_frames = 2

        def __call__(
            self, *, videos: list[torch.Tensor], do_sample_frames: bool
        ) -> dict[str, object]:
            assert not do_sample_frames
            frames = videos[0][:, 0, 0, 0].to(torch.float32)
            pixels = frames.reshape(1, -1, 1, 1).expand(1, -1, 2, 3)
            positions = torch.tensor([[[[0, 0], [0, 1]], [[1, 0], [1, 1]]]])
            return {
                "pixel_values_videos": pixels,
                "video_position_ids": positions,
            }

    decoder = VideoDecoder()
    monkeypatch.setattr(video_decoder, "VideoDecoderWrapper", VideoDecoder)

    class Preprocessor:
        model_type = "gemma4_unified"
        video_processor = VideoProcessor()
        preproc_executor = None

        async def _flatten_and_load_data_by_modality(
            self, _items: object, _modality: Modality
        ) -> list[object]:
            return [decoder]

    result = asyncio.run(
        PositionedEncoderAdapter().preprocess_encoder_items(Preprocessor(), [], Modality.VIDEO)
    )

    assert result is not None
    assert decoder.indices == [0, 2]
    assert decoder.closed
    assert result.mm_inputs["pixel_values_videos"][:, 0].tolist() == [0, 0, 2, 2]


@pytest.mark.parametrize(
    ("modality", "position_key", "position_shape"),
    [
        (Modality.IMAGE, "image_position_ids", (2, 4, 4)),
        (Modality.VIDEO, "video_position_ids", (2, 2, 2, 4)),
    ],
)
def test_visual_processor_rejects_positions_without_xy_pairs(
    processor: Processor, modality: Modality, position_key: str, position_shape: tuple[int, ...]
) -> None:
    processor.outputs[modality][position_key] = torch.zeros(position_shape)
    with pytest.raises(ValueError, match=r"patches, 2\]"):
        preprocess(processor, modality)
