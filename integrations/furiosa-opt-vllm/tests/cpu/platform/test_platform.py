from contextlib import nullcontext
from importlib.metadata import EntryPoint, EntryPoints
from pathlib import Path
from typing import Final, Literal, TypedDict, get_args

import pytest
import torch
from pydantic import ValidationError
from support import refusal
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
from typing_extensions import override
from vllm.config import DeviceConfig, ECTransferConfig, KVTransferConfig, VllmConfig
from vllm.config.speculative import DraftSampleMethod, SpeculativeMethod
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs import EngineInput, embeds_input, tokens_input
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.models import ModelRegistry
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.config import LOGITSPROCS_GROUP
from furiosa_opt_vllm.decoder import speculative
from furiosa_opt_vllm.decoder.config.request import validate_request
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


HANDED: Final = {"kv_transfer_params": {"do_remote_prefill": True}}


@pytest.mark.parametrize(
    ("params", "draws", "served"),
    [
        (SamplingParams(temperature=1.0, top_p=0.8, top_k=1000), True, True),
        (SamplingParams(temperature=0.7, seed=42, min_tokens=60, max_tokens=60), True, True),
        (SamplingParams(temperature=1.0, extra_args=HANDED), True, True),
        (
            SamplingParams(temperature=0, ignore_eos=True, min_tokens=9, extra_args=HANDED),
            False,
            True,
        ),
        (SamplingParams(temperature=1.0), False, False),
        (SamplingParams(temperature=0, min_tokens=9), False, False),
        (SamplingParams(temperature=0, extra_args={"other": 1}), True, False),
        (SamplingParams(temperature=1.0, min_p=0.1), True, False),
        (SamplingParams(temperature=1.0, logprobs=1), True, False),
        (SamplingParams(temperature=1.0, repetition_penalty=1.1), True, False),
        (SamplingParams(temperature=1.0, logit_bias={1: 0.5}), True, False),
    ],
)
def test_admits_draws_a_decoder_makes(params: SamplingParams, draws: bool, served: bool) -> None:
    """A decoder that draws on the device takes a temperature, top k, top p and seed; no decoder
    changes a score or reports one."""
    refusing = nullcontext() if served else pytest.raises(Refused, match="serves only|draws")
    with refusing:
        validate_request(tokens_input([1, 2]), params, draws=draws)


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
    monkeypatch.setattr(speculative, "find_spec", lambda _: None)
    with pytest.raises(ImportError, match="arctic-inference"):
        _ = arguments.create_engine_config()


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(("given", "taken"), [(None, 16), (32, 32)], ids=["unset", "given"])
def test_defaults_block_size(given: int | None, taken: int, served: Path) -> None:
    """Without --block-size, vLLM pages the blocks of the engine's caches."""
    config = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, block_size=given
    ).create_engine_config()
    assert config.cache_config.block_size == taken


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


class Identity(LogitsProcessor):
    @override
    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        del ctx
        return logits


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Custom logits processors", when="unsupported")
def test_refuses_processors(served: Path) -> None:
    """A processor reads scores a decoder call does not return."""
    arguments = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        logits_processors=[Identity],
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
def test_refuses_watermarked(method: Method, drafting: DraftSampleMethod, served: Path) -> None:
    """Watermarked speculation preserves upstream refusal reasons for each draft policy."""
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
        else "Watermarking supports only dflash, dspark, eagle, eagle3 and mtp speculative "
        + "decoding, and not DFlash2 and LiLiCorr candidate-head drafters yet."
    )
    assert str(refused) == reason
    arguments.watermark_config = None
    if method == Method.MODEL and drafting == "probabilistic":
        assert refusal(arguments) == "speculative_config.draft_sample_method"
    else:
        assert arguments.create_engine_config().speculative_config is not None
