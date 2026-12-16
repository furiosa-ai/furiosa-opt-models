"""Unsupported serving features stop configuration or loading before device execution."""

from pathlib import Path
from typing import Final, cast

import pytest
from conftest import refusal
from integrations.conftest import INVENTORY
from pydantic import ValidationError
from transformers import AutoConfig
from vllm.engine.arg_utils import EngineArgs

import furiosa_opt_engine as engine
from furiosa_opt_vllm.admission import Refused
from furiosa_opt_vllm.decoder import encoder

MODEL: Final = "Qwen/Qwen3-0.6B"
NO_ADAPTER: Final = "adapters: unsupported, the Qwen3ForCausalLM {} implementation takes no adapter"


class _EncoderLoads:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def parse(self, _checkpoint: object) -> None:
        raise self.error


class _EncoderOptions:
    def __init__(self, error: Exception) -> None:
        self.loads = _EncoderLoads(error)

    def encoder(self) -> _EncoderLoads:
        return self.loads


def test_decoder_without_a_media_encoder_returns_none() -> None:
    error = engine.NoMediaEncoderError("the checkpoint has no media encoder")

    assert (
        encoder(
            cast(engine.LoadOptions, _EncoderOptions(error)),
            cast(engine.Checkpoint, object()),
            cast(engine.Device, object()),
        )
        is None
    )


def test_invalid_encoder_configuration_value_error_propagates() -> None:
    error = ValueError(
        "Qwen3ForCausalLM: no implementation serves the checkpoint: "
        "encoder: unsupported, a decoder holds no media encoder that loads alone; "
        "config: invalid, rope_theta is missing"
    )

    with pytest.raises(ValueError) as raised:
        encoder(
            cast(engine.LoadOptions, _EncoderOptions(error)),
            cast(engine.Checkpoint, object()),
            cast(engine.Device, object()),
        )

    assert raised.value is error


def test_other_unsupported_encoder_value_error_propagates() -> None:
    error = NotImplementedError("the encoder configuration is unsupported")

    with pytest.raises(NotImplementedError) as raised:
        encoder(
            cast(engine.LoadOptions, _EncoderOptions(error)),
            cast(engine.Checkpoint, object()),
            cast(engine.Device, object()),
        )

    assert raised.value is error


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature("Context extension past the trained length")
def test_refuses_extension(served: Path) -> None:
    """Startup names the model for a rotary scaling override the engine does not compute."""
    arguments = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        hf_overrides={
            "rope_parameters": {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 1000000.0}
        },
    )
    assert refusal(arguments) == "model"


@pytest.mark.feature("Generic multimodal decoder inputs (images, video, audio)", when="unsupported")
def test_refuses_multimodal(tmp_path: Path) -> None:
    """A load of a vision-language checkpoint whole is refused before any weight is read, since the
    engine lists only its media encoder; a load of the media encoder alone is admitted."""
    AutoConfig.from_pretrained(
        "unsloth/gemma-4-12b-it-NVFP4",
        revision=INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
    ).save_pretrained(tmp_path)
    checkpoint = engine.Checkpoint(tmp_path)
    with pytest.raises(NotImplementedError, match="a media encoder loads alone"):
        engine.LoadOptions().parse(checkpoint)
    engine.LoadOptions().encoder().parse(checkpoint)


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("lora_target_modules", ["o_proj"]),
        ("lora_target_modules", ["qkv_proj", "o_proj"]),
        ("lora_dtype", "float16"),
        ("fully_sharded_loras", True),
        ("enable_tower_connector_lora", True),
        ("max_lora_cls_labels", 4),
        ("max_lora_rank", 64),
        ("max_loras", 3),
    ],
)
def test_refuses_lora_settings(served: Path, option: str, value: object) -> None:
    """Startup refuses each LoRA setting the engine's adapter terms cannot honor, naming it."""
    arguments = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, enable_lora=True
    )
    setattr(arguments, option, value)
    assert refusal(arguments) == option


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("model", "revision", "quantization", "reason"),
    [
        (
            "furiosa-ai/Qwen3-8B-FP8",
            INVENTORY.revisions["furiosa-ai/Qwen3-8B-FP8"],
            None,
            NO_ADAPTER.format("8B"),
        ),
        (MODEL, INVENTORY.revisions[MODEL], "fp8_per_tensor", NO_ADAPTER.format("0.6B")),
    ],
    ids=["block-scaled", "quantized"],
)
def test_refuses_lora_on_loads_without_adapters(
    tmp_path: Path, model: str, revision: str, quantization: str | None, reason: str
) -> None:
    """Startup refuses LoRA from checkpoint configuration when the decoder takes no adapter."""
    AutoConfig.from_pretrained(model, revision=revision).save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        enable_lora=True,
        quantization=quantization,
    )
    with pytest.raises(ValidationError) as error:
        _ = arguments.create_engine_config()
    refused = error.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(refused, Refused)
    assert (refused.option, refused.requirement) == ("model", reason)
