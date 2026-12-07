"""NPU contract for SGLang's Gemma 4 media encoder adapter."""

from __future__ import annotations

import pytest
import torch
from integrations.conftest import Device
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

from furiosa_opt_sglang.decoder import PES
from furiosa_opt_sglang.encoder import EncoderModel
from furiosa_opt_sglang.encoder_adapter import require_adapter

MODEL = "unsloth/gemma-4-12b-it-NVFP4"
REVISION = "b1f649734b34aa5575b03d186abd1b9be3d0d5c4"


@pytest.mark.feature("Disaggregated encoder and encoder caches")
def test_gemma4_adapter_runs_sglang_image_video_and_audio_items() -> None:
    """The adapter filters processor padding and returns each live row from actual NPU calls."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    import furiosa_opt_engine as engine

    directory = snapshot_download(
        MODEL,
        revision=REVISION,
        allow_patterns=["*.json", "*.safetensors"],
    )
    config = AutoConfig.from_pretrained(directory)
    with Device.open(1) as chips, chips.bind():
        device = engine.Device(engine.Placement.visible(list(chips.chips), PES))
        encoder = engine.EncoderLoadOptions().load(engine.Checkpoint(directory), device)
        assert isinstance(encoder, engine.Encoder)
        adapter = require_adapter(config.architectures)
        model = EncoderModel(encoder, device, adapter)

        image = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros((2, encoder.vision_input_width)),
            model_specific_data={
                "image_grid_thw": torch.tensor([[1, 1, 2]]),
                "image_position_ids": torch.tensor([[0, 0], [-1, -1]]),
            },
        )
        video = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=torch.zeros((2, encoder.vision_input_width)),
            model_specific_data={
                "video_grid_thw": torch.tensor([[1, 1, 2]]),
                "video_position_ids": torch.tensor([[0, 0], [-1, -1]]),
            },
        )
        audio = MultimodalDataItem(
            modality=Modality.AUDIO,
            feature=torch.zeros((3, encoder.audio_input_width)),
            model_specific_data={
                "audio_feature_lens_raw": torch.tensor([2]),
                "feature_attention_mask": torch.tensor([True, True, False]),
            },
        )

        outputs = (
            model.get_image_feature([image]),
            model.get_video_feature([video]),
            model.get_audio_feature([audio]),
        )
        assert [tuple(output.shape) for output in outputs] == [
            (1, encoder.output_width),
            (1, encoder.output_width),
            (2, encoder.output_width),
        ]
        assert all(output.dtype == torch.bfloat16 for output in outputs)
