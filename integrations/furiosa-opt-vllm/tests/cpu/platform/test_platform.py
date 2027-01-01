import shutil
from importlib.metadata import EntryPoint, EntryPoints
from pathlib import Path
from typing import Final, Literal, TypedDict, get_args

import pytest
import torch
from huggingface_hub import hf_hub_download
from pydantic import ValidationError
from support import refusal
from tests.integrations.inventory import INVENTORY
from transformers import (
    AutoConfig,
    BambaConfig,
    BertConfig,
    CLIPConfig,
    MambaConfig,
    PretrainedConfig,
    Qwen3MoeConfig,
    WhisperConfig,
    XLMRobertaConfig,
)
from vllm.config import DeviceConfig, ECTransferConfig, KVTransferConfig, VllmConfig, speculative
from vllm.config.speculative import DraftSampleMethod, SpeculativeMethod
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs import EngineInput, embeds_input, tokens_input
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.models import ModelRegistry
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor import LOGITSPROCS_GROUP
from vllm.v1.sample.logits_processor.builtin import MinPLogitsProcessor

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder.schedule import AsyncScheduler
from furiosa_opt_vllm.decoder.speculative import Method
from furiosa_opt_vllm.platform import Platform

# Every speculative method vLLM names.
UPSTREAM: Final = frozenset(map(str, get_args(SpeculativeMethod)))


def test_opens_visible_chips(monkeypatch: pytest.MonkeyPatch) -> None:
    """A local rank names the chip at its rank in the runtime's mask of visible chips."""
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "5,3")
    assert [Platform.device_id_to_physical_device_id(rank) for rank in range(2)] == [5, 3]


@pytest.mark.parametrize(
    ("inputs", "params", "option"),
    [
        (tokens_input([1, 2]), SamplingParams(temperature=1.0), "sampling_params"),
        (
            tokens_input([1, 2]),
            SamplingParams(temperature=0, logprobs=1),
            "sampling_params",
        ),
        (
            embeds_input(torch.zeros(2, 8)),
            SamplingParams(temperature=0),
            "prompt_embeds",
        ),
    ],
    ids=["sampling", "logprobs", "embeddings"],
)
def test_refuses_unserved_requests(
    inputs: EngineInput, params: SamplingParams, option: str
) -> None:
    """A request that needs vocabulary scores or takes embeddings is refused before it is queued."""
    with pytest.raises(Refused) as error:
        Platform.validate_request(inputs, params)
    assert error.value.option == option


@pytest.mark.parametrize("name", sorted(UPSTREAM - set(Method)))
@pytest.mark.feature(name="Speculative decoding (EAGLE, MTP, Medusa, MLP, parallel drafting)")
def test_refuses_unbuilt_methods(name: str) -> None:
    """Admission refuses every speculative method vLLM names but ngram, suffix and a draft model."""
    with pytest.raises(Refused) as error:
        _ = Method.parse(name)
    assert error.value.option == "speculative_config.method"


@pytest.mark.parametrize(
    ("section", "option", "value"),
    [
        ("parallel", "data_parallel_backend", "ray"),
        ("parallel", "prefill_context_parallel_size", 2),
        ("parallel", "decode_context_parallel_size", 2),
        ("parallel", "nnodes", 2),
        ("parallel", "enable_expert_parallel", True),
        ("cache", "cache_dtype", "float32"),
        ("cache", "kv_cache_dtype_skip_layers", [0]),
    ],
)
@pytest.mark.usefixtures("platform_env")
def test_names_option(
    section: Literal["parallel", "cache"],
    option: str,
    value: str | int | bool | list[int],
) -> None:
    """Startup names the unsupported parallel or cache option it refuses."""
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    target = config.parallel_config if section == "parallel" else config.cache_config
    setattr(target, option, value)
    with pytest.raises(Refused) as error:
        Platform.check_and_update_config(config)
    assert error.value.option == option


@pytest.mark.usefixtures("platform_env")
def test_names_missing_package(served: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Suffix decoding without Arctic Inference stops startup with the package's name."""
    arguments = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={"method": "suffix", "num_speculative_tokens": 3},
    )
    # vLLM refuses before the platform sees the configuration, so the plugin does not check.
    monkeypatch.setattr(speculative, "has_arctic_inference", lambda: False)
    with pytest.raises(ImportError, match="arctic-inference"):
        _ = arguments.create_engine_config()


class Ignored(TypedDict, total=False):
    quantization: QuantizationMethods
    cpu_offload_gb: float
    offload_group_size: int
    load_format: str
    kv_transfer_config: KVTransferConfig
    ec_transfer_config: ECTransferConfig


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("ignored", "option"),
    [
        pytest.param(
            Ignored(quantization="fp8"),
            "quantization",
            marks=pytest.mark.feature(name="Online quantization"),
        ),
        (Ignored(cpu_offload_gb=1), "cpu_offload_gb"),
        (Ignored(offload_group_size=2), "offload_group_size"),
        (Ignored(load_format="safetensors"), "load_format"),
        (Ignored(load_format="pt"), "load_format"),
        pytest.param(
            Ignored(
                kv_transfer_config=KVTransferConfig(
                    kv_connector="ExampleConnector", kv_role="kv_both"
                )
            ),
            "kv_transfer_config",
            marks=pytest.mark.feature(
                name="Disaggregated prefill and KV connectors (NIXL, Mooncake, MoRIIO, LMCache)",
                when="unsupported",
            ),
        ),
        pytest.param(
            Ignored(
                ec_transfer_config=ECTransferConfig(
                    ec_connector="ECExampleConnector", ec_role="ec_both"
                )
            ),
            "ec_transfer_config",
            marks=pytest.mark.feature(
                name="Disaggregated encoder and encoder caches", when="unsupported"
            ),
        ),
        pytest.param(
            Ignored(
                ec_transfer_config=ECTransferConfig(
                    ec_connector="ECExampleConnector", ec_role="ec_consumer"
                )
            ),
            "ec_transfer_config",
            marks=pytest.mark.feature(
                name="Disaggregated encoder and encoder caches", when="unsupported"
            ),
        ),
    ],
)
def test_refuses_ignored(ignored: Ignored, option: str, served: Path) -> None:
    """Startup names each requested option the plugin cannot honor."""
    arguments = EngineArgs(model=str(served), dtype="bfloat16", skip_tokenizer_init=True, **ignored)
    assert refusal(arguments) == option


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("model", "chips", "block"),
    [("Qwen/Qwen3.6-35B-A3B-FP8", 2, 16), ("Qwen/Qwen3.8-Flash-Next-FP8", 4, 1024)],
)
def test_schedules_gated_delta_as_compiled(
    model: str, chips: int, block: int, tmp_path: Path
) -> None:
    """Blocks take the compiled size, and steps overlap."""
    published = hf_hub_download(model, "config.json", revision=INVENTORY.revisions[model])
    _ = shutil.copy(published, tmp_path)
    config = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        tensor_parallel_size=chips,
        max_model_len=1024,
        enable_prefix_caching=False,
    ).create_engine_config()
    assert config.cache_config.block_size == block
    assert config.scheduler_config.async_scheduling
    assert config.scheduler_config.get_scheduler_cls() is AsyncScheduler


@pytest.mark.usefixtures("platform_env")
def test_refuses_experts(tmp_path: Path) -> None:
    """Startup refuses routed-expert output rather than silently omitting it."""
    Qwen3MoeConfig(architectures=["Qwen3MoeForCausalLM"]).save_pretrained(tmp_path)
    assert (
        refusal(
            EngineArgs(
                model=str(tmp_path),
                dtype="bfloat16",
                skip_tokenizer_init=True,
                enable_return_routed_experts=True,
            )
        )
        == "enable_return_routed_experts"
    )


@pytest.mark.usefixtures("platform_env")
def test_refuses_kernels(served: Path) -> None:
    """Startup reports a model refusal when its architecture has no compiled kernels."""

    def unbuilt(architecture: str) -> bool:
        # Given only the name, the engine refuses an architecture without kernels as unimplemented
        # and asks one with a checkpoint loader for its fields.
        checkpoint = engine.Checkpoint({"config.json": {"architectures": [architecture]}}, {})
        try:
            _ = engine.CausalLM(checkpoint)
        except NotImplementedError:
            return True
        except ValueError:
            return False
        return False

    config = AutoConfig.from_pretrained(served)
    config.architectures = [next(filter(unbuilt, sorted(ModelRegistry.get_supported_archs())))]
    config.save_pretrained(served)
    assert (
        refusal(EngineArgs(model=str(served), dtype="bfloat16", skip_tokenizer_init=True))
        == "model"
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "config",
    [
        CLIPConfig(architectures=["CLIPModel"]),
        # BGE-M3's architecture; vLLM's model reads a field Transformers no longer defaults.
        XLMRobertaConfig.from_dict(
            {"architectures": ["XLMRobertaModel"], "position_embedding_type": "absolute"}
        ),
        BertConfig(architectures=["BertModel"]),
        WhisperConfig(architectures=["WhisperForConditionalGeneration"]),
        MambaConfig(architectures=["MambaForCausalLM"]),
        BambaConfig(architectures=["BambaForCausalLM"]),
    ],
    ids=["contrastive", "retrieval", "encoder", "encoder-decoder", "recurrent", "hybrid"],
)
def test_refuses_families(config: PretrainedConfig, tmp_path: Path) -> None:
    """Startup refuses a checkpoint of a family the engine lists no model of from its config, with
    the engine's reason, which names the architecture."""
    config.save_pretrained(tmp_path)
    arguments = EngineArgs(model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True)
    with pytest.raises(ValidationError) as error:
        _ = arguments.create_engine_config()
    refused = error.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(refused, Refused)
    assert config.architectures is not None
    (architecture,) = config.architectures
    assert (refused.option, refused.requirement) == (
        "model",
        f"{architecture}: unsupported, no model of this kind is implemented",
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("runner", ["0", "1"], ids=["v1", "v2"])
@pytest.mark.feature(name="Custom logits processors", when="unsupported")
def test_refuses_processors(served: Path, monkeypatch: pytest.MonkeyPatch, runner: str) -> None:
    """A processor reads scores a decoder call does not return, under either model runner."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", runner)
    arguments = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        logits_processors=[MinPLogitsProcessor],
    )
    assert refusal(arguments) == "logits_processors"


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Custom logits processors", when="unsupported")
def test_refuses_installed_processors(served: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM applies a processor an installed package registers to every request, so startup refuses
    it as one the command line names."""
    registered = EntryPoint("custom", "package:Processor", LOGITSPROCS_GROUP)

    def installed(*, group: str) -> EntryPoints:
        return EntryPoints([registered]).select(group=group)

    monkeypatch.setattr("furiosa_opt_vllm.config.entry_points", installed)
    arguments = EngineArgs(model=str(served), dtype="bfloat16", skip_tokenizer_init=True)
    assert refusal(arguments) == "logits_processors"


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Watermarking", when="unsupported")
def test_refuses_a_watermark(served: Path) -> None:
    """A watermark draws from scores a decoder call does not return."""
    arguments = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, watermark_config={"key": 7}
    )
    assert refusal(arguments) == "watermark_config"


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("method", list(Method))
@pytest.mark.parametrize("drafting", ["greedy", "probabilistic"])
def test_refuses_watermarked(
    method: Method, drafting: DraftSampleMethod, served: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Watermarked speculation preserves upstream refusal reasons for each draft policy."""
    monkeypatch.setattr(speculative, "has_arctic_inference", lambda: True)
    arguments = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        watermark_config={"key": 7, "allow_target_only_watermarking": True},
        speculative_config={
            "method": method,
            "model": str(served),
            "num_speculative_tokens": 3,
            "draft_sample_method": drafting,
        },
    )
    with pytest.raises(ValidationError) as error:
        arguments.create_engine_config()
    refused = error.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(refused, ValueError) and not isinstance(refused, Refused)
    reason = (
        "Speculative decoding with watermarking requires draft_sample_method='probabilistic'."
        if drafting == "greedy"
        else "Watermarking supports only autoregressive model-based speculative decoding."
    )
    assert str(refused) == reason
    arguments.watermark_config = None
    if method == Method.MODEL and drafting == "probabilistic":
        assert refusal(arguments) == "speculative_config.draft_sample_method"
    else:
        assert arguments.create_engine_config().speculative_config is not None
