"""Unsupported serving features stop configuration or loading before device execution."""

from pathlib import Path
from typing import Final, Literal

import pytest
from conftest import refusal, refused
from integrations.conftest import INVENTORY
from pydantic import ValidationError
from transformers import AutoConfig
from vllm.config import ECTransferConfig
from vllm.engine.arg_utils import EngineArgs

import furiosa_opt_engine as engine
from furiosa_opt_vllm.admission import Refused

MODEL: Final = "Qwen/Qwen3-0.6B"
NO_ADAPTER: Final = "adapters: unsupported, the Qwen3ForCausalLM {} implementation takes no adapter"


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


@pytest.mark.feature("Multimodal inputs (images, video, audio)")
def test_loads_gemma4_decoder_and_encoder(tmp_path: Path) -> None:
    """The unified Gemma 4 checkpoint selects its served decoder and existing media encoder."""
    AutoConfig.from_pretrained(
        "unsloth/gemma-4-12b-it-NVFP4",
        revision=INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
    ).save_pretrained(tmp_path)
    checkpoint = engine.Checkpoint(tmp_path)
    decoder = engine.Decoder(checkpoint)
    encoder = engine.Encoder(checkpoint)
    assert decoder.architecture == "Gemma4UnifiedForConditionalGeneration"
    assert decoder.output == engine.decoder.Output.TOKENS
    assert len(decoder.cache.groups) == 6
    assert encoder.output_width == 3840
    assert encoder.vision_input_width == 6912
    assert encoder.audio_input_width == 640


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature("Disaggregated encoder and encoder caches")
def test_admits_gemma4_encoder_cache_consumer(tmp_path: Path) -> None:
    """A Gemma 4 decoder may consume rows written by its encoder through ECExampleConnector."""
    AutoConfig.from_pretrained(
        "unsloth/gemma-4-12b-it-NVFP4",
        revision=INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
    ).save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role="ec_consumer",
            ec_connector_extra_config={"shared_storage_path": str(tmp_path / "cache")},
        ),
    )

    configured = arguments.create_engine_config()

    assert configured.ec_transfer_config is not None
    assert configured.ec_transfer_config.ec_role == "ec_consumer"


@pytest.mark.feature("Disaggregated encoder and encoder caches")
def test_gemma4_encoder_cache_consumer_contract_accepts_supported_config() -> None:
    """The shared EC contract admits the Gemma 4 consumer without loading engine options."""
    from types import SimpleNamespace
    from typing import cast

    from vllm.config import VllmConfig

    from furiosa_opt_vllm.admission import CONTRACTS

    (contract,) = tuple(item for item in CONTRACTS if item.option == "ec_transfer_config")
    config = cast(
        VllmConfig,
        cast(
            object,
            SimpleNamespace(
                ec_transfer_config=ECTransferConfig(
                    ec_connector="ECExampleConnector",
                    ec_role="ec_consumer",
                ),
                is_mm_encoder_only=False,
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="gemma4_unified")
                ),
            ),
        ),
    )

    assert contract.accepts(config)


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature("Disaggregated encoder and encoder caches")
@pytest.mark.parametrize(
    ("connector", "role"),
    [
        pytest.param("OtherConnector", "ec_consumer", id="other-connector"),
        pytest.param("ECExampleConnector", "ec_both", id="producer-and-consumer-role"),
    ],
)
def test_refuses_unsupported_gemma4_encoder_cache_consumer(
    tmp_path: Path,
    connector: Literal["OtherConnector", "ECExampleConnector"],
    role: Literal["ec_consumer", "ec_both"],
) -> None:
    """A Gemma 4 consumer must use the example connector's consumer-only role."""
    AutoConfig.from_pretrained(
        "unsloth/gemma-4-12b-it-NVFP4",
        revision=INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
    ).save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        ec_transfer_config=ECTransferConfig(
            ec_connector=connector,
            ec_role=role,
            ec_connector_extra_config={"shared_storage_path": str(tmp_path / "cache")},
        ),
    )

    error = refused(arguments)

    assert (error.option, error.requirement) == (
        "ec_transfer_config",
        "serves ECExampleConnector producers and Gemma 4 consumers",
    )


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
