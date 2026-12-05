"""Unsupported serving features stop configuration or loading before device execution."""

from pathlib import Path
from typing import Literal

import pytest
from test_vllm_platform import refusal, refused
from transformers import AutoConfig
from vllm.config import ECTransferConfig
from vllm.engine.arg_utils import EngineArgs

import furiosa_opt_engine as engine
from furiosa_opt_vllm.admission import Refused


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
    AutoConfig.from_pretrained("unsloth/gemma-4-12b-it-NVFP4").save_pretrained(tmp_path)
    checkpoint = engine.Checkpoint(tmp_path)
    engine.DecoderLoadOptions().parse(checkpoint)
    engine.EncoderLoadOptions().parse(checkpoint)


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature("Disaggregated encoder and encoder caches")
def test_admits_gemma4_encoder_cache_consumer(tmp_path: Path) -> None:
    """A Gemma 4 decoder may consume rows written by its encoder through ECExampleConnector."""
    AutoConfig.from_pretrained("unsloth/gemma-4-12b-it-NVFP4").save_pretrained(tmp_path)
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
    AutoConfig.from_pretrained("unsloth/gemma-4-12b-it-NVFP4").save_pretrained(tmp_path)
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
@pytest.mark.feature("Long contexts, up to the compiled window")
def test_bounds_context_by_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """A context one position past the decoder's window stops startup, naming the option and the
    window, even where vLLM allows a context past the checkpoint's own; the window itself serves."""
    from vllm import LLM, SamplingParams

    def start(context: int) -> LLM:
        return LLM(model="Qwen/Qwen3-0.6B", dtype="bfloat16", max_model_len=context, max_num_seqs=1)

    # The checkpoint declares 40960 positions; its decoder is compiled for 131072.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    llm = start(131072)
    try:
        greedy = SamplingParams(temperature=0, max_tokens=1)
        output = llm.generate("The capital of France is", greedy)[0].outputs[0]
    finally:
        llm.llm_engine.engine_core.shutdown()
    assert "Paris" in output.text
    # The engine core runs in this process, so the load's refusal reaches the test; it runs last,
    # as the error's frames keep the refused load's chip.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with pytest.raises(Refused) as refused:
        _ = start(131073)
    assert (refused.value.option, refused.value.requirement) == (
        "max_model_len",
        "requires max_model_len at most 131072",
    )
