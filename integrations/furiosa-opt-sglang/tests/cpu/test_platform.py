"""The plugin rejects unsupported server options before a scheduler loads the model."""

from pathlib import Path

import pytest
from integrations.conftest import INVENTORY
from sglang.srt.server_args import ServerArgs, prepare_server_args
from transformers import AutoConfig

import furiosa_opt_engine as engine
from furiosa_opt_sglang.platform import (
    Hierarchical,
    Platform,
    Recurrent,
    Refused,
    Requested,
    Resolved,
)


@pytest.mark.parametrize("shared", [True, False])
def test_native_llama_fp8_requires_separate_prefixes(shared: bool, tmp_path: Path) -> None:
    """Admission refuses shared prefixes before a scheduler starts this native FP8 model."""
    AutoConfig.from_pretrained(
        "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic",
        revision="442e7f522277df12f53d63e8384087af31fbfc4b",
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


@pytest.mark.parametrize(
    ("flags", "option"),
    [
        pytest.param(
            ["--enable-lora"],
            "enable_lora",
            marks=pytest.mark.feature("LoRA", when="unsupported"),
        ),
        (["--lora-paths", "adapter=/nonexistent"], "lora_paths"),
        pytest.param(
            ["--speculative-algorithm", "EAGLE"],
            "speculative_algorithm",
            marks=pytest.mark.feature(
                "Speculative decoding (EAGLE, MTP, Medusa, MLP, parallel draft models)",
                when="unsupported",
            ),
        ),
        pytest.param(
            ["--quantization", "awq"],
            "quantization",
            marks=pytest.mark.feature("Online quantization", when="unsupported"),
        ),
        pytest.param(
            ["--quantization", "fp8"],
            "quantization",
            marks=pytest.mark.feature("Online quantization", when="unsupported"),
            id="fp8",
        ),
        (["--quantization-param-path", "/tmp/kv-scales.json"], "quantization_param_path"),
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
                "Disaggregated prefill and KV connectors (NIXL, Mooncake, MoRIIO, LMCache)",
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
            marks=pytest.mark.feature("Watermarking", when="unsupported"),
            id="watermark",
        ),
        pytest.param(
            ["--reasoning-parser", "qwen3", "--enable-strict-thinking"],
            "enable_strict_thinking",
            marks=pytest.mark.feature("Tool calling and reasoning outputs"),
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


@pytest.mark.feature("FP8 KV cache", when="unsupported")
@pytest.mark.parametrize("dtype", ["fp8_e4m3"])
def test_refuses_unserved_cache(dtype: str) -> None:
    """Startup refuses a cache dtype the engine does not cache the model in, with the engine's
    reason, before a scheduler starts."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            "--kv-cache-dtype",
            dtype,
        ]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == "model_path"


def test_refuses_tensor_parallel_encoder_only() -> None:
    """The encoder-only adapter loads one chip and refuses a requested multi-chip TP layout."""
    arguments = prepare_server_args(
        ["--model-path", "Qwen/Qwen3-1.7B", "--encoder-only", "--tp-size", "2"]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == "tp_size"


@pytest.mark.feature("FP8 KV cache")
def test_refuses_quantization_param_path_with_fp8_cache() -> None:
    """Checkpoint quantization metadata cannot override the pool's unit FP8 scales."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--kv-cache-dtype",
            "fp8_e4m3",
            "--quantization-param-path",
            "/tmp/kv-scales.json",
        ]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == "quantization_param_path"


@pytest.mark.feature("FP8 KV cache")
def test_admits_fp8_cache_for_qwen3_8b(tmp_path: Path) -> None:
    """The native fp8 spelling admits the pinned unquantized Qwen3-8B config."""
    from transformers import AutoConfig

    AutoConfig.from_pretrained(
        "Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218"
    ).save_pretrained(tmp_path)
    arguments = prepare_server_args(["--model-path", str(tmp_path), "--kv-cache-dtype", "fp8_e4m3"])
    arguments._raw_input = {
        "model_path": str(tmp_path),
        "kv_cache_dtype": "fp8_e4m3",
        "dtype": "auto",
        "load_format": "auto",
        "device": None,
        "attention_backend": None,
        "prefill_attention_backend": None,
        "decode_attention_backend": None,
    }
    Platform().apply_server_args_defaults(arguments)
    assert Resolved.parse(arguments).kv_cache_dtype == "fp8_e4m3"


def test_reads_only_options_sglang_declares() -> None:
    """Every option the platform reads is an SGLang server option, so none reads as missing."""
    declared = set(ServerArgs.__annotations__)
    for served in (Requested, Resolved, Recurrent, Hierarchical):
        assert set(served.model_fields) <= declared, served.__name__


NGRAM = ("--speculative-algorithm", "NGRAM", "--speculative-ngram-max-bfs-breadth", "1")
STANDALONE = (
    "--speculative-algorithm",
    "STANDALONE",
    "--speculative-draft-model-path",
    "Qwen/Qwen3-0.6B",
    "--speculative-draft-model-revision",
    INVENTORY.revisions["Qwen/Qwen3-0.6B"],
)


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
            NGRAM,
            "speculative_algorithm",
            "serves no speculative decoding in --encoder-only mode",
        ),
    ],
    ids=["kv-cache-dtype", "deterministic", "hierarchical-cache", "speculative"],
)
def test_refuses_encoder_options(flags: tuple[str, ...], option: str, requirement: str) -> None:
    """Encoder-only mode refuses decoder-only cache, attention and speculation options."""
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


# The hierarchical cache with the host pool the plugin builds, sized as SGLang's default.
HIERARCHICAL = ("--enable-hierarchical-cache", "--hicache-ratio", "2")


@pytest.mark.parametrize(
    ("flags", "option", "requirement"),
    [
        (
            ("--hicache-host-memory-mode", "buffer_only"),
            "hicache_host_memory_mode",
            "keeps host pages as a cache tier; omit --hicache-host-memory-mode",
        ),
        (
            ("--hicache-io-backend", "direct"),
            "hicache_io_backend",
            "moves host pages through the engine; omit --hicache-io-backend",
        ),
        (
            ("--hicache-mem-layout", "layer_first"),
            "hicache_mem_layout",
            "keeps host pages in the engine's layout; omit --hicache-mem-layout",
        ),
        (
            ("--enable-memory-saver",),
            "enable_memory_saver",
            "releases no memory under a hierarchical cache yet; omit --enable-memory-saver",
        ),
    ],
    ids=["buffer-only", "io-backend", "layout", "memory-saver"],
)
@pytest.mark.feature("KV cache offloading")
def test_refuses_hierarchical_cache(flags: tuple[str, ...], option: str, requirement: str) -> None:
    """Hierarchical cache options the engine's host pool would ignore are refused by name and
    reason."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            *HIERARCHICAL,
            *flags,
        ]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert (error.value.option, error.value.requirement) == (option, requirement)


@pytest.mark.feature("KV cache offloading")
def test_refuses_sizing_hierarchical_cache_by_host_memory() -> None:
    """SGLang sizes a host pool by the host memory only for the device pools it builds itself, so
    the engine's needs a ratio or a size."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            "--enable-hierarchical-cache",
        ]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert (error.value.option, error.value.requirement) == (
        "hicache_host_memory_fraction",
        "sizes the hierarchical cache by --hicache-ratio or --hicache-size",
    )


@pytest.mark.feature("KV cache offloading")
def test_refuses_recurrent_offloading() -> None:
    """The recurrent policy refuses a host tier that stores attention pages, not state."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            *HIERARCHICAL,
        ]
    )
    with pytest.raises(Refused) as error:
        Recurrent.parse(arguments)
    assert error.value.option == "enable_hierarchical_cache"


@pytest.mark.parametrize(
    "size", [("--hicache-ratio", "2"), ("--hicache-size", "4")], ids=["ratio", "size"]
)
@pytest.mark.feature("KV cache offloading")
def test_accepts_hierarchical_cache_of_given_size(size: tuple[str, str]) -> None:
    """A hierarchical cache sized by a ratio or a size starts."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            "--enable-hierarchical-cache",
            *size,
        ]
    )
    arguments.resolve_once()
    assert arguments.resolved_dict()["enable_hierarchical_cache"]


@pytest.mark.feature("KV cache offloading")
def test_accepts_file_storage_backend() -> None:
    """The engine's hierarchical host pool can persist pages through SGLang HiCacheFile."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            *HIERARCHICAL,
            "--hicache-storage-backend",
            "file",
        ]
    )
    arguments.resolve_once()
    assert arguments.hicache_storage_backend == "file"


@pytest.mark.feature("KV cache offloading")
def test_accepts_native_storage_backend() -> None:
    """SGLang owns selection of a native HiCache storage backend such as its simulator."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            *HIERARCHICAL,
            "--hicache-storage-backend",
            "sim",
            "--hicache-storage-backend-extra-config",
            '{"sim_write_gbps":0}',
        ]
    )
    arguments.resolve_once()
    assert arguments.hicache_storage_backend == "sim"
    assert arguments.hicache_storage_backend_extra_config == '{"sim_write_gbps":0}'


@pytest.mark.parametrize(
    ("flags", "option", "requirement"),
    [
        (
            ("--speculative-algorithm", "NGRAM", "--speculative-ngram-max-bfs-breadth", "2"),
            "speculative_ngram_max_bfs_breadth",
            "requires speculative_ngram_max_bfs_breadth=1",
        ),
        (
            (*NGRAM, "--speculative-ngram-min-bfs-breadth", "2"),
            "speculative_ngram_min_bfs_breadth",
            "requires speculative_ngram_min_bfs_breadth=1",
        ),
        (
            (*STANDALONE, "--speculative-eagle-topk", "2"),
            "speculative_eagle_topk",
            "requires speculative_eagle_topk=1",
        ),
        (
            (*NGRAM, "--speculative-adaptive"),
            "speculative_adaptive",
            "does not support speculative_adaptive",
        ),
        (
            (*NGRAM, "--speculative-ngram-external-corpus-path", "/nonexistent"),
            "speculative_ngram_external_corpus_path",
            "does not support speculative_ngram_external_corpus_path",
        ),
        (
            (*NGRAM, "--speculative-ngram-external-sam-budget", "1"),
            "speculative_ngram_external_sam_budget",
            "does not support speculative_ngram_external_sam_budget",
        ),
        (
            (*STANDALONE, "--enable-memory-saver"),
            "enable_memory_saver",
            "releases no memory under speculative decoding yet; omit --enable-memory-saver",
        ),
    ],
    ids=["max-breadth", "min-breadth", "topk", "adaptive", "corpus", "sam-budget", "sleep"],
)
@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
def test_refuses_speculation(flags: tuple[str, ...], option: str, requirement: str) -> None:
    """Speculative options outside one chain a request are refused by name and reason."""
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
    assert (error.value.option, error.value.requirement) == (option, requirement)


@pytest.mark.feature("Context extension past the trained length")
def test_refuses_extension(tmp_path: Path) -> None:
    """The engine refuses a rotary scaling it does not compute before reading a weight."""
    config = AutoConfig.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    ).to_dict()
    config["rope_parameters"] = {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 1000000.0}
    with pytest.raises(ValueError, match=r'rope_type "dynamic"'):
        _ = engine.Decoder(engine.Checkpoint(tmp_path, config=config))
