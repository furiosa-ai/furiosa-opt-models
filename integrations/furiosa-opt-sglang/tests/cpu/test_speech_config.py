"""The speech checkpoints keep their decoder dimensions in nested config sections."""

import json
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.cpu,
    pytest.mark.filterwarnings(
        "ignore:Triton is not supported on current platform, roll back to CPU.:UserWarning"
    ),
]


@pytest.fixture(scope="module", autouse=True)
def register_speech_configs() -> None:
    from furiosa_opt_sglang.hooks import register

    register()


@pytest.mark.parametrize(
    ("model_type", "architecture", "section"),
    [
        pytest.param(
            "qwen3_asr",
            "Qwen3ASRForConditionalGeneration",
            "text_config",
            marks=pytest.mark.feature("Speech transcription"),
        ),
        pytest.param(
            "qwen3_tts",
            "Qwen3TTSForConditionalGeneration",
            "talker_config",
            marks=pytest.mark.feature("Speech generation"),
        ),
    ],
)
def test_speech_checkpoint_uses_published_decoder_shape(
    tmp_path: Path, model_type: str, architecture: str, section: str
) -> None:
    """The published flat ASR and talker TTS layouts must not fall back to default KV heads."""
    from sglang.srt.utils.hf_transformers_utils import get_config, get_hf_text_config

    decoder = {
        "model_type": "qwen3" if section == "text_config" else "qwen3_tts_talker",
        "hidden_size": 2048,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_hidden_layers": 28,
        "vocab_size": 151936 if section == "text_config" else 3072,
        "codec_eos_token_id": 2150,
    }
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": [architecture],
                "dtype": "bfloat16",
                section: decoder,
                "audio_config": {"d_model": 1280},
                "speaker_encoder_config": {"sample_rate": 24000},
            }
        )
    )
    config = get_config(str(tmp_path), trust_remote_code=False)
    text = get_hf_text_config(config)
    shape = (text.hidden_size, text.num_attention_heads, text.num_key_value_heads, text.head_dim)
    assert shape == (
        2048,
        16,
        8,
        128,
    )
    assert 16 * 2 * text.num_key_value_heads * text.head_dim * 2 == 65536
    if section == "talker_config":
        assert config.talker_config.codec_eos_token_id == 2150
        assert config.speaker_encoder_config.sample_rate == 24000
    else:
        assert config.thinker_config.audio_config.d_model == 1280
