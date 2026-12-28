"""The plugin rejects unsupported server options before a scheduler loads the model."""

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from integrations.conftest import INVENTORY
from sglang.srt.server_args import ServerArgs, prepare_server_args
from transformers import AutoConfig

import furiosa_opt_engine as engine
from furiosa_opt_sglang.platform import (
    DRAFT_PLACEMENT_ENV,
    SCORES,
    DraftPlacement,
    Hierarchical,
    Platform,
    Recurrent,
    Refused,
    Requested,
    Resolved,
    Speculations,
    Standalone,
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
                "Speculative decoding (EAGLE, MTP, Medusa, MLP, parallel drafting)"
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
        (["--quantization-param-path", "/nonexistent"], "quantization_param_path"),
        (["--device", "cuda"], "device"),
        (["--dtype", "float32"], "dtype"),
        (["--kv-cache-dtype", "fp8_e5m2"], "kv_cache_dtype"),
        (["--attention-backend", "flashinfer"], "attention_backend"),
        (["--prefill-attention-backend", "flashinfer"], "prefill_attention_backend"),
        (["--decode-attention-backend", "flashinfer"], "decode_attention_backend"),
        (["--model-impl", "transformers"], "model_impl"),
        (["--cpu-offload-gb", "4"], "cpu_offload_gb"),
        (["--offload-group-size", "2"], "offload_group_size"),
        (["--kt-weight-path", "/nonexistent"], "kt_weight_path"),
        (["--modelopt-quant", "fp8"], "modelopt_quant"),
        (["--enable-fp32-lm-head"], "enable_fp32_lm_head"),
        (["--enable-torch-compile"], "enable_torch_compile"),
        (["--enable-two-batch-overlap"], "enable_two_batch_overlap"),
        (["--enable-pdmux"], "enable_pdmux"),
        (["--uno-lora-path", "/nonexistent"], "uno_lora_path"),
        (["--page-size", "64"], "page_size"),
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


# Servers with and without vocabulary scores, and the options that need them.
BF16 = ("Qwen/Qwen3-1.7B", [])
FP8 = ("RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic", ["--disable-radix-cache"])
SPECULATIVE = (
    "Qwen/Qwen3-1.7B",
    ["--speculative-algorithm", "NGRAM", "--speculative-ngram-max-bfs-breadth", "1"],
)
STRICT = ["--reasoning-parser", "qwen3", "--enable-strict-thinking"]


def resolve(served: tuple[str, list[str]], flags: list[str]) -> None:
    model, own = served
    revision = INVENTORY.revisions[model]
    prepare_server_args(
        ["--model-path", model, "--revision", revision, *own, *flags]
    ).resolve_once()


@pytest.mark.parametrize("served", [BF16, FP8], ids=["bf16", "fp8"])
@pytest.mark.parametrize("flags", [[], ["--enable-watermark"], STRICT])
def test_reads_scores(served: tuple[str, list[str]], flags: list[str]) -> None:
    """A causal model's steps read vocabulary scores, for requests and for the options that need
    them."""
    resolve(served, flags)
    assert os.environ[SCORES] == "1"


@pytest.mark.parametrize(
    ("flags", "option"),
    [(["--enable-watermark"], "enable_watermark"), (STRICT, "enable_strict_thinking")],
    ids=["watermark", "strict-thinking"],
)
def test_refuses_options_without_scores(
    flags: list[str],
    option: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A speculative server reads no scores: its requests stay greedy, and an option that changes
    the scores stops startup."""
    monkeypatch.setenv(SCORES, "1")
    resolve(SPECULATIVE, [])
    assert os.environ[SCORES] == "0"
    with pytest.raises(Refused) as error:
        resolve(SPECULATIVE, flags)
    assert error.value.option == option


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


def test_reads_draft_placement_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Standalone drafts accept a physical placement through the plugin environment setting."""
    monkeypatch.setenv(DRAFT_PLACEMENT_ENV, '{"chips":[2],"pes":[0,8]}')
    arguments = prepare_server_args(["--model-path", "Qwen/Qwen3-1.7B", *STANDALONE])

    options = Speculations.parse(arguments)

    assert isinstance(options, Standalone)
    assert options.draft_placement == DraftPlacement(chips=(2,), pes=(0, 8))


@pytest.mark.parametrize(
    "placement",
    [
        "{",
        '{"chips":[],"pes":[0,8]}',
        '{"chips":[2,2],"pes":[0,8]}',
        '{"chips":[2],"pes":[0,0]}',
        '{"chips":[2],"pes":[0,9]}',
    ],
    ids=["json", "empty", "duplicate-chip", "empty-pes-range", "unknown-pe"],
)
def test_refuses_invalid_draft_placement_environment(
    monkeypatch: pytest.MonkeyPatch, placement: str
) -> None:
    """Malformed IDs, PE ranges and JSON fail before the draft worker loads."""
    monkeypatch.setenv(DRAFT_PLACEMENT_ENV, placement)
    arguments = prepare_server_args(["--model-path", "Qwen/Qwen3-1.7B", *STANDALONE])

    with pytest.raises(Refused) as error:
        _ = Speculations.parse(arguments)

    assert error.value.option == DRAFT_PLACEMENT_ENV
    assert error.value.requirement.startswith("invalid placement:")


@pytest.mark.parametrize("flags", [(), NGRAM], ids=["disabled", "ngram"])
def test_requires_standalone_for_draft_placement(
    monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    """The plugin placement setting cannot silently do nothing for another algorithm."""
    monkeypatch.setenv(DRAFT_PLACEMENT_ENV, '{"chips":[2],"pes":[0,8]}')
    arguments = prepare_server_args(["--model-path", "Qwen/Qwen3-1.7B", *flags])

    with pytest.raises(Refused) as error:
        _ = Speculations.parse(arguments)

    assert error.value.option == DRAFT_PLACEMENT_ENV
    assert error.value.requirement == "requires speculative_algorithm=STANDALONE"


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


@pytest.mark.feature("Watermarking")
def test_accepts_watermarking() -> None:
    """The platform admits SGLang's host-side TextSeal selector."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--enable-watermark",
            "--watermark-config",
            '{"key":"1"}',
        ]
    )
    arguments.resolve_once()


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
            ("--hicache-storage-backend", "file"),
            "hicache_storage_backend",
            "keeps the hierarchical cache in host memory; omit --hicache-storage-backend",
        ),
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
    ids=["storage", "buffer-only", "io-backend", "layout", "memory-saver"],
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
            (*STANDALONE, "--speculative-dsa-topk-backend", "flashinfer"),
            "speculative_dsa_topk_backend",
            "uses the engine's draft model implementation",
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
    ids=[
        "max-breadth",
        "min-breadth",
        "topk",
        "dsa-topk-backend",
        "adaptive",
        "corpus",
        "sam-budget",
        "sleep",
    ],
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


AWQ = {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}}
MODELOPT = '{"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "FP8"}}'


@pytest.fixture
def stored(tmp_path: Path) -> Path:
    """Qwen3-0.6B's config alone, which declares no quantization."""
    AutoConfig.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    ).save_pretrained(tmp_path)
    return tmp_path


def test_refuses_a_quantization_the_engine_does_not_serve(stored: Path) -> None:
    """Startup refuses a checkpoint quantized only by its hf_quant_config.json rather than load it
    as BF16."""
    (stored / "hf_quant_config.json").write_text(MODELOPT)
    arguments = prepare_server_args(["--model-path", str(stored)])
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == "model_path"


@pytest.mark.parametrize(
    ("quantization", "declared", "reason"),
    [
        ("fp8", {}, "fp8 is not the draft checkpoint's own quantization, BF16"),
        ("fp8", AWQ, "fp8 is not the draft checkpoint's own quantization, awq"),
    ],
    ids=["bf16", "awq"],
)
@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
def test_refuses_a_draft_quantization_other_than_its_own(
    quantization: str, declared: dict[str, object], reason: str, stored: Path
) -> None:
    """A draft quantization the operator names is refused by both names unless it is the draft
    checkpoint's own, before a draft weight downloads."""
    path = stored / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | declared))
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            "--speculative-algorithm",
            "STANDALONE",
            "--speculative-draft-model-path",
            str(stored),
            "--speculative-draft-model-quantization",
            quantization,
        ]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == "speculative_draft_model_quantization"
    assert reason in error.value.requirement


@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
def test_refuses_a_draft_the_engine_does_not_serve(stored: Path) -> None:
    """Startup refuses a draft quantized only by its hf_quant_config.json, before a draft weight
    downloads."""
    (stored / "hf_quant_config.json").write_text(MODELOPT)
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            "--speculative-algorithm",
            "STANDALONE",
            "--speculative-draft-model-path",
            str(stored),
        ]
    )
    with pytest.raises(Refused) as error:
        arguments.resolve_once()
    assert error.value.option == "speculative_draft_model_path"


@pytest.mark.parametrize(
    "quantization", [(), ("--speculative-draft-model-quantization", "unquant")]
)
@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
def test_accepts_a_stored_draft(quantization: tuple[str, ...], stored: Path) -> None:
    """A BF16 draft loads as stored, unset or with `unquant`."""
    arguments = prepare_server_args(
        [
            "--model-path",
            "Qwen/Qwen3-1.7B",
            "--revision",
            INVENTORY.revisions["Qwen/Qwen3-1.7B"],
            "--speculative-algorithm",
            "STANDALONE",
            "--speculative-draft-model-path",
            str(stored),
            *quantization,
        ]
    )
    arguments.resolve_once()
