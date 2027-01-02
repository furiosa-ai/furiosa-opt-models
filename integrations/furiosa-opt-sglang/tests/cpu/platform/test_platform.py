"""The plugin rejects unsupported server options before a scheduler loads the model."""

import shutil
from itertools import chain
from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.server_args import ServerArgs, prepare_server_args
from tests.integrations.inventory import INVENTORY

from furiosa_opt_sglang import Refused, register
from furiosa_opt_sglang.config import REQUESTED, SERVED
from furiosa_opt_sglang.decoder.config.cache import HIERARCHICAL, RECURRENT
from furiosa_opt_sglang.decoder.config.drafting import ALGORITHMS, ATTENTION, DRAFT, SPECULATION
from furiosa_opt_sglang.encoder.config import ENCODER_ONLY
from furiosa_opt_sglang.platform import Platform


@pytest.fixture(scope="module")
def plugin() -> None:
    """The plugin's registrations, which SGLang loads before it resolves a server's options."""
    register()


@pytest.mark.filterwarnings("ignore:Triton is not supported:UserWarning")
@pytest.mark.usefixtures("plugin")
@pytest.mark.parametrize(
    ("model", "chips", "page"),
    [("Qwen/Qwen3.6-35B-A3B-FP8", 2, 16), ("Qwen/Qwen3.8-Flash-Next-FP8", 4, 1024)],
)
def test_schedules_gated_delta_as_compiled(
    model: str, chips: int, page: int, tmp_path: Path
) -> None:
    """Pages take the compiled size, and steps overlap."""
    published = hf_hub_download(model, "config.json", revision=INVENTORY.revisions[model])
    _ = shutil.copy(published, tmp_path)
    arguments = prepare_server_args(
        [
            "--model-path",
            str(tmp_path),
            "--tp-size",
            str(chips),
            "--context-length",
            "1024",
            "--disable-radix-cache",
        ]
    )
    arguments.resolve_once()
    resolved = resolved_view(arguments)
    assert (resolved.page_size, resolved.disable_overlap_schedule) == (page, False)


@pytest.mark.parametrize(
    ("flags", "option"),
    [
        pytest.param(
            ["--enable-lora"],
            "enable_lora",
            marks=pytest.mark.feature(name="LoRA", when="unsupported"),
        ),
        (["--lora-paths", "adapter=/nonexistent"], "lora_paths"),
        pytest.param(
            ["--speculative-algorithm", "EAGLE"],
            "speculative_algorithm",
            marks=pytest.mark.feature(
                name="Speculative decoding (EAGLE, MTP, Medusa, MLP, parallel drafting)"
            ),
        ),
        pytest.param(
            ["--quantization", "awq"],
            "quantization",
            marks=pytest.mark.feature(name="Online quantization", when="unsupported"),
        ),
        pytest.param(
            ["--quantization", "fp8"],
            "quantization",
            marks=pytest.mark.feature(name="Online quantization", when="unsupported"),
            id="fp8",
        ),
        (["--quantization-param-path", "/nonexistent"], "quantization_param_path"),
        (["--device", "cuda"], "device"),
        (["--dtype", "float32"], "dtype"),
        (["--kv-cache-dtype", "fp8_e5m2"], "kv_cache_dtype"),
        (["--attention-backend", "flashinfer"], "attention_backend"),
        (["--prefill-attention-backend", "flashinfer"], "prefill_attention_backend"),
        (["--decode-attention-backend", "flashinfer"], "decode_attention_backend"),
        (["--startup-weight-load-mode", "overlap"], "startup_weight_load_mode"),
        pytest.param(
            ["--disaggregation-mode", "prefill"],
            "disaggregation_mode",
            marks=pytest.mark.feature(
                name="Disaggregated prefill and KV connectors (NIXL, Mooncake, MoRIIO, LMCache)",
                when="unsupported",
            ),
        ),
        (["--load-format", "dummy"], "load_format"),
        (["--enable-unified-cache-external-linker"], "enable_unified_cache_external_linker"),
        (["--ple-offload-embedding"], "ple_offload_embedding"),
        (["--return-hidden-states-mode", "last"], "enable_return_hidden_states"),
        (["--language-only"], "language_only"),
        pytest.param(
            ["--enable-watermark"],
            "enable_watermark",
            marks=pytest.mark.feature(name="Watermarking", when="unsupported"),
            id="watermark",
        ),
        pytest.param(
            ["--reasoning-parser", "qwen3", "--enable-strict-thinking"],
            "enable_strict_thinking",
            marks=pytest.mark.feature(name="Tool calling and reasoning outputs"),
            id="strict-thinking",
        ),
    ],
)
def test_refuses_unsupported_option(flags: list[str], option: str) -> None:
    """Startup names the refused option, also when SGLang derives it from another flag."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            *flags,
        ]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == option


def test_refuses_tensor_parallel_encoder_only() -> None:
    """The encoder-only adapter loads one chip and refuses a requested multi-chip TP layout."""
    arguments = prepare_server_args(
        ["--model-path", "Qwen/Qwen3-1.7B", "--encoder-only", "--tp-size", "2"]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == "tp_size"


def test_reads_only_options_sglang_declares() -> None:
    """Every option the platform reads is an SGLang server option, so none reads as missing."""
    tables = (REQUESTED, SERVED, ATTENTION, DRAFT, SPECULATION, *ALGORITHMS.values())
    contracts = [*chain(*tables), *RECURRENT, *HIERARCHICAL, *ENCODER_ONLY]
    assert {contract.option for contract in contracts} <= set(ServerArgs.__annotations__)


@pytest.mark.parametrize(
    ("flags", "option", "requirement"),
    [
        (
            ("--kv-cache-dtype", "bf16"),
            "kv_cache_dtype",
            "uses no KV cache in --encoder-only mode",
        ),
        (
            ("--enable-deterministic-inference",),
            "enable_deterministic_inference",
            "applies to decoder attention only",
        ),
        (
            ("--enable-hierarchical-cache",),
            "enable_hierarchical_cache",
            "uses no KV cache in --encoder-only mode",
        ),
        (
            ("--speculative-algorithm", "NGRAM", "--speculative-ngram-max-bfs-breadth", "1"),
            "speculative_algorithm",
            "serves no speculative decoding in --encoder-only mode",
        ),
        (
            ("--quantization", "fp8"),
            "quantization",
            "loads the encoder's own BF16 weights; omit --quantization",
        ),
    ],
    ids=["kv-cache-dtype", "deterministic", "hierarchical-cache", "speculative", "quantization"],
)
def test_refuses_encoder_options(flags: tuple[str, ...], option: str, requirement: str) -> None:
    """Encoder-only mode refuses decoder-only cache, attention, speculation and quantization
    options, which its load would otherwise ignore."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            "--encoder-only",
            *flags,
        ]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert (error.value.option, error.value.requirement) == (option, requirement)


def test_accepts_embedding_offload_options_without_the_offload() -> None:
    """The per-layer embedding offload's storage options take no effect while it is off."""
    flags = ["--ple-offload-backend", "file", "--ple-offload-dir", "/tmp/ple"]
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            *flags,
        ]
    )
    arguments.resolve_once()
    assert arguments.resolved_dict()["ple_offload_dir"] == "/tmp/ple"


def test_uses_host_device_name() -> None:
    assert Platform().get_device() == "cpu"


def test_reports_host_memory_and_process_backend() -> None:
    platform = Platform()
    assert platform.get_device_total_memory() > 0
    assert platform.get_torch_distributed_backend_str() == "gloo"
