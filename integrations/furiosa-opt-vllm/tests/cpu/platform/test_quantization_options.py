"""Startup takes a checkpoint's own quantization, and one at load where the engine applies it."""

from pathlib import Path
from typing import TypedDict

import pytest
from pydantic import ValidationError
from support import refusal, refused
from tests.integrations.inventory import INVENTORY
from transformers import AutoConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.quantization import QuantizationMethods

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.checkpoint import Location, Source
from furiosa_opt_vllm.decoder.config.online import quantization


class Online(TypedDict, total=False):
    quantization: QuantizationMethods
    quantization_config: dict[str, object]


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Online quantization")
@pytest.mark.parametrize(
    "settings",
    [
        Online(quantization="fp8_per_tensor"),
        Online(quantization="online", quantization_config={"linear": "fp8_per_tensor"}),
    ],
    ids=["shorthand", "linear"],
)
def test_quantizes_online(settings: Online, served: Path) -> None:
    """vLLM's per-tensor online FP8 asks a load of the BF16 checkpoint for the engine's."""
    arguments = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, **settings
    )
    assert quantization(arguments.create_model_config()) == engine.Quantization.FP8_PER_TENSOR


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Online quantization")
@pytest.mark.parametrize(
    ("settings", "option"),
    [
        (Online(quantization="fp8_per_block"), "quantization"),
        (Online(quantization="fp8_per_channel"), "quantization"),
        (Online(quantization="mxfp8"), "quantization"),
        (
            Online(
                quantization="online",
                quantization_config={"linear": "fp8_per_tensor", "ignore": ["lm_head"]},
            ),
            "quantization_config.ignore",
        ),
        (
            Online(
                quantization="online",
                quantization_config={"targets": {"re:.*_proj": "fp8_per_tensor"}},
            ),
            "quantization_config.targets",
        ),
        (
            Online(
                quantization="online",
                quantization_config={
                    "linear": {"weight": "fp8_per_tensor_static", "activation": "fp8_per_token"}
                },
            ),
            "quantization_config.linear.activation",
        ),
    ],
    ids=["block", "channel", "mxfp8", "ignore", "targets", "activation"],
)
def test_refuses_online_quantization(settings: Online, option: str, served: Path) -> None:
    """Startup names each online quantization option a load of a BF16 checkpoint cannot apply."""
    arguments = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, **settings
    )
    assert refusal(arguments) == option


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Online quantization")
def test_refuses_an_unquantizable_checkpoint_before_its_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Hub checkpoint whose size the engine does not quantize is refused from its config alone,
    before the plugin downloads any weight."""

    def fetch(source: Source) -> Location:
        raise AssertionError(f"{source.model} downloaded for a refused quantization")

    monkeypatch.setattr(Source, "fetch", fetch)
    arguments = EngineArgs(
        model="Qwen/Qwen3-8B",
        revision=INVENTORY.revisions["Qwen/Qwen3-8B"],
        dtype="bfloat16",
        skip_tokenizer_init=True,
        quantization="fp8_per_tensor",
    )
    with pytest.raises(ValidationError) as error:
        _ = arguments.create_engine_config()
    refused = error.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(refused, Refused)
    assert refused.option == "model"
    assert "the load quantizes the checkpoint" in refused.requirement


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("named", [None, "fp8"], ids=["detected", "named"])
def test_keeps_quantization(named: QuantizationMethods | None, tmp_path: Path) -> None:
    """Checkpoint quantization remains accepted whether detected or explicitly named."""
    config = AutoConfig.from_pretrained(
        "Qwen/Qwen3-8B", revision=INVENTORY.revisions["Qwen/Qwen3-8B"]
    )
    config.quantization_config = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }
    config.save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True, quantization=named
    )
    assert arguments.create_engine_config().model_config.quantization == "fp8"


PER_TOKEN_FP8 = "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic"


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("shared", [True, False])
def test_per_token_fp8_requires_separate_prefixes(shared: bool, tmp_path: Path) -> None:
    """Activations quantized per token are admitted only with per-request KV storage."""
    AutoConfig.from_pretrained(
        PER_TOKEN_FP8, revision=INVENTORY.revisions[PER_TOKEN_FP8]
    ).save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        kv_cache_dtype="bfloat16",
        max_model_len=40960,
        enable_prefix_caching=shared,
    )
    if shared:
        assert refusal(arguments) == "enable_prefix_caching"
    else:
        assert arguments.create_engine_config().model_config.quantization == "compressed-tensors"


@pytest.mark.usefixtures("platform_env")
def test_separate_prefixes_follow_the_format(tmp_path: Path) -> None:
    """The checkpoint's quantization format decides, whichever model declares it."""
    declared = AutoConfig.from_pretrained(
        PER_TOKEN_FP8, revision=INVENTORY.revisions[PER_TOKEN_FP8]
    )
    config = AutoConfig.from_pretrained(
        "Qwen/Qwen3-8B", revision=INVENTORY.revisions["Qwen/Qwen3-8B"]
    )
    config.quantization_config = declared.quantization_config
    config.save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True, enable_prefix_caching=True
    )
    assert refusal(arguments) == "enable_prefix_caching"


# The pinned NVFP4 checkpoint declares W4A4; the operator names the W4A16 the engine runs.
W4A16 = {
    "quantization_config": {
        "quant_method": "modelopt",
        "quant_algo": "W4A16_NVFP4",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "input_activations": None,
            }
        },
        "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
    }
}


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("named", [None, "modelopt_fp4"], ids=["detected", "native-option"])
def test_admits_nvfp4(named: str | None, tmp_path: Path) -> None:
    """The pinned ModelOpt NVFP4 config, named W4A16, loads by default or with vLLM's option."""
    AutoConfig.from_pretrained(
        "nvidia/Llama-3.1-8B-Instruct-NVFP4",
        revision=INVENTORY.revisions["nvidia/Llama-3.1-8B-Instruct-NVFP4"],
    ).save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        skip_tokenizer_init=True,
        enable_prefix_caching=False,
        quantization=named,
        hf_overrides=W4A16,
    )
    config = arguments.create_engine_config()
    assert config.model_config.quantization == "modelopt_fp4"
    assert config.cache_config.cache_dtype == "bfloat16"
    assert config.cache_config.enable_prefix_caching is False


@pytest.mark.usefixtures("platform_env")
def test_refuses_mismatch(served: Path) -> None:
    """vLLM rejects its native ModelOpt method before it can leave a BF16 checkpoint unchanged."""
    arguments = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        quantization="modelopt_fp4",
    )
    with pytest.raises(ValidationError):
        _ = arguments.create_engine_config()


@pytest.mark.usefixtures("platform_env")
def test_refuses_fp8_cache(tmp_path: Path) -> None:
    """vLLM's ModelOpt-derived FP8 default is refused for a model compiled with BF16 cache."""
    AutoConfig.from_pretrained(
        "nvidia/Llama-3.1-8B-Instruct-NVFP4",
        revision=INVENTORY.revisions["nvidia/Llama-3.1-8B-Instruct-NVFP4"],
    ).save_pretrained(tmp_path)
    refusal = refused(
        EngineArgs(
            model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True, hf_overrides=W4A16
        )
    )
    assert refusal.option == "model"
    assert "the implementation caches keys and values in BF16" in refusal.requirement
