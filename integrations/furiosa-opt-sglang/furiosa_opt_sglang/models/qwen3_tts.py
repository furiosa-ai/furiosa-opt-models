"""Registry marker for Qwen3-TTS, whose weights the replacement worker loads with the engine."""

from torch import nn


class Qwen3TTSForConditionalGeneration(nn.Module):
    """SGLang architecture entry; the plugin worker owns execution and never instantiates it."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError("Qwen3-TTS must run through furiosa-opt-sglang's engine worker")


EntryClass = Qwen3TTSForConditionalGeneration
