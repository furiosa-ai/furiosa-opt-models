"""Startup takes a checkpoint's own quantization, by default or by its name."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from sglang.srt.server_args import prepare_server_args
from tests.integrations.inventory import INVENTORY
from transformers import AutoConfig

from furiosa_opt_sglang import Refused

PER_TOKEN_FP8 = "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic"


@pytest.mark.parametrize("shared", [True, False])
def test_per_token_fp8_requires_separate_prefixes(shared: bool, tmp_path: Path) -> None:
    """Activations quantized per token are admitted only with per-request KV storage."""
    AutoConfig.from_pretrained(
        PER_TOKEN_FP8, revision=INVENTORY.revisions[PER_TOKEN_FP8]
    ).save_pretrained(tmp_path)
    flags = [] if shared else ["--disable-radix-cache"]
    arguments = prepare_server_args(
        [
            "--model-path",
            str(tmp_path),
            "--context-length",
            "40960",
            "--kv-cache-dtype",
            "bf16",
            *flags,
        ]
    )
    if shared:
        with pytest.raises(Refused) as error:
            arguments.resolve_once()
        assert error.value.option == "disable_radix_cache"
    else:
        arguments.resolve_once()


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
    with pytest.raises(Refused) as error:
        prepare_server_args(["--model-path", str(tmp_path)]).resolve_once()
    assert error.value.option == "disable_radix_cache"


def sidecar(directory: Path) -> None:
    """Moves config.json's quantization to ModelOpt's hf_quant_config.json beside it."""
    path = directory / "config.json"
    config = json.loads(path.read_text())
    declared = config.pop("quantization_config")
    path.write_text(json.dumps(config))
    (directory / "hf_quant_config.json").write_text(json.dumps({"quantization": declared}))


def fp8(directory: Path) -> None:
    """Declares ModelOpt FP8 in config.json in place of NVFP4."""
    path = directory / "config.json"
    config = json.loads(path.read_text())
    config["quantization_config"]["quant_algo"] = "FP8"
    path.write_text(json.dumps(config))


@pytest.mark.parametrize(
    ("model", "quantization", "edit"),
    [
        ("Qwen/Qwen3-1.7B", "modelopt_fp4", None),
        ("Qwen/Qwen3-1.7B", "modelopt", None),
        pytest.param("nvidia/Llama-3.1-8B-Instruct-NVFP4", "modelopt_fp4", sidecar, id="sidecar"),
        ("nvidia/Llama-3.1-8B-Instruct-NVFP4", "modelopt_fp8", None),
        pytest.param("nvidia/Llama-3.1-8B-Instruct-NVFP4", "modelopt_fp4", fp8, id="fp8-algorithm"),
    ],
)
def test_refuses_mismatch(
    model: str, quantization: str, edit: Callable[[Path], None] | None, tmp_path: Path
) -> None:
    """An explicit method must be the one config.json declares, which the engine loads."""
    AutoConfig.from_pretrained(model, revision=INVENTORY.revisions[model]).save_pretrained(tmp_path)
    if edit is not None:
        edit(tmp_path)
    arguments = prepare_server_args(["--model-path", str(tmp_path), "--quantization", quantization])
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == "quantization"


def test_refuses_fp8_mismatch() -> None:
    """A compressed-tensors FP8 checkpoint refuses the NVFP4 method, SGLang's own check included."""
    model = "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic"
    flags = ["--model-path", model, "--revision", INVENTORY.revisions[model]]
    arguments = prepare_server_args([*flags, "--quantization", "modelopt_fp4"])
    with pytest.raises(ValueError, match="compressed-tensors"):
        arguments.resolve_once()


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

OVERRIDE = ["--json-model-override-args", json.dumps(W4A16)]


@pytest.mark.parametrize(
    ("model", "quantization", "override"),
    [
        ("nvidia/Llama-3.1-8B-Instruct-NVFP4", None, OVERRIDE),
        ("nvidia/Llama-3.1-8B-Instruct-NVFP4", "modelopt", OVERRIDE),
        ("nvidia/Llama-3.1-8B-Instruct-NVFP4", "modelopt_fp4", OVERRIDE),
        ("RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic", "compressed-tensors", []),
    ],
    ids=["auto", "modelopt", "native-option", "compressed-tensors"],
)
def test_admits_own_method(model: str, quantization: str | None, override: list[str]) -> None:
    """The checkpoint config works by default and with SGLang's matching native option."""
    flags = [
        "--model-path",
        model,
        "--revision",
        INVENTORY.revisions[model],
        "--kv-cache-dtype",
        "bf16",
        "--disable-radix-cache",
        *override,
    ]
    if quantization is not None:
        flags.extend(["--quantization", quantization])
    arguments = prepare_server_args(flags)
    arguments.resolve_once()
    assert arguments.disable_radix_cache is True
