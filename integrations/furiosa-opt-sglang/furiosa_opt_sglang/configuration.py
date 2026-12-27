"""Speech checkpoint configs with the decoder geometry SGLang must schedule."""

from typing import Any

from sglang.srt.configs.qwen3_asr import Qwen3ASRConfig
from transformers import PretrainedConfig, Qwen3Config


class ASRConfig(Qwen3ASRConfig):
    """Translate the published flat ASR config into SGLang's thinker layout."""

    def __init__(
        self,
        audio_config: dict[str, Any] | None = None,
        text_config: dict[str, Any] | None = None,
        thinker_config: dict[str, Any] | PretrainedConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if thinker_config is None and text_config is not None:
            thinker_config = {"audio_config": audio_config, "text_config": text_config}
        super().__init__(thinker_config=thinker_config, **kwargs)


class TTSConfig(PretrainedConfig):
    """Expose the talker's text config while retaining the voice and codec parameters."""

    model_type = "qwen3_tts"

    def __init__(
        self,
        talker_config: dict[str, Any] | PretrainedConfig | None = None,
        speaker_encoder_config: dict[str, Any] | PretrainedConfig | None = None,
        **kwargs: Any,
    ) -> None:
        self.talker_config = (
            Qwen3Config(**(talker_config or {}))
            if isinstance(talker_config, dict) or talker_config is None
            else talker_config
        )
        self.speaker_encoder_config = (
            PretrainedConfig(**(speaker_encoder_config or {}))
            if isinstance(speaker_encoder_config, dict) or speaker_encoder_config is None
            else speaker_encoder_config
        )
        self.text_config = self.talker_config
        super().__init__(**kwargs)

    def get_text_config(self, decoder: bool = False) -> PretrainedConfig:
        return self.talker_config
