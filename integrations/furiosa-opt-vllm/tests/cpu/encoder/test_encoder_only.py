"""An encoder-only instance is refused the options of the decoder it does not run."""

from pathlib import Path
from typing import TypedDict

import pytest
from support import refusal, refused
from tests.integrations.inventory import INVENTORY
from transformers import AutoConfig
from vllm.config import ECTransferConfig
from vllm.config.cache import CacheDType
from vllm.engine.arg_utils import EngineArgs


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("option", "value"), [("tensor_parallel_size", 2), ("quantization", "fp8_per_tensor")]
)
@pytest.mark.feature(name="Disaggregated encoder and encoder caches")
def test_refuses_encoder_only_load_options(tmp_path: Path, option: str, value: object) -> None:
    """An encoder-only instance loads a BF16 checkpoint's own weights on rank 0's chip alone."""
    config = AutoConfig.from_pretrained(
        "unsloth/gemma-4-12b-it-NVFP4",
        revision=INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
    )
    del config.quantization_config
    config.save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector", ec_role="ec_producer"
        ),
    )
    setattr(arguments, option, value)
    assert refusal(arguments) == option


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Disaggregated encoder and encoder caches")
def test_refuses_encoder_only_without_a_registered_adapter(tmp_path: Path) -> None:
    """Encoder-only startup refuses an architecture before checkpoint verification."""
    from transformers import LlavaConfig

    LlavaConfig(architectures=["LlavaForConditionalGeneration"]).save_pretrained(tmp_path)
    arguments = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role="ec_producer",
        ),
    )

    rejection = refused(arguments)
    assert rejection.option == "model"
    assert "no vLLM encoder input adapter is registered" in rejection.requirement


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="KV cache offloading")
def test_refuses_offloading_on_an_encoder_only_instance(tmp_path: Path) -> None:
    """An encoder-only instance runs a checkpoint's media encoder alone, which caches no
    attention."""
    AutoConfig.from_pretrained(
        "unsloth/gemma-4-12b-it-NVFP4",
        revision=INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
    ).save_pretrained(tmp_path)
    producer = ECTransferConfig(ec_connector="ECExampleConnector", ec_role="ec_producer")
    arguments = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        ec_transfer_config=producer,
        kv_offloading_size=1,
    )
    refusal = refused(arguments)
    assert (refusal.option, refusal.requirement) == (
        "kv_offloading_size",
        "offloads the attention cache of a decoder, which an encoder-only instance does not run",
    )


class DecoderOption(TypedDict, total=False):
    """Decoder-only arguments refused on an encoder-only instance."""

    enable_lora: bool
    kv_cache_dtype: CacheDType
    speculative_config: dict[str, object]


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Disaggregated encoder and encoder caches")
@pytest.mark.parametrize(
    ("overrides", "env", "option"),
    [
        (DecoderOption(enable_lora=True), {}, "enable_lora"),
        (DecoderOption(kv_cache_dtype="fp8"), {}, "cache_dtype"),
        (DecoderOption(kv_cache_dtype="bfloat16"), {}, "cache_dtype"),
        (DecoderOption(), {"VLLM_BATCH_INVARIANT": "1"}, "VLLM_BATCH_INVARIANT"),
        (
            DecoderOption(speculative_config={"method": "ngram", "num_speculative_tokens": 3}),
            {},
            "speculative_config",
        ),
    ],
    ids=["lora", "kv-fp8", "kv-bf16", "batch-invariant", "speculative"],
)
def test_refuses_decoder(
    overrides: DecoderOption,
    env: dict[str, str],
    option: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An encoder-only instance refuses decoder-only options: LoRA, KV cache dtype, batch
    invariance and speculation."""
    AutoConfig.from_pretrained(
        "unsloth/gemma-4-12b-it-NVFP4",
        revision=INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
    ).save_pretrained(tmp_path)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    producer = ECTransferConfig(ec_connector="ECExampleConnector", ec_role="ec_producer")
    arguments = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        ec_transfer_config=producer,
        **overrides,
    )
    assert refusal(arguments) == option
