"""Startup names each speculative option and draft the plugin does not serve."""

import json
from pathlib import Path

import pytest
from sglang.srt.server_args import prepare_server_args
from tests.integrations.inventory import INVENTORY
from transformers import AutoConfig

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused
from furiosa_opt_sglang.decoder.config.drafting import (
    DRAFT_PLACEMENT_ENV,
    DraftPlacement,
    speculation,
)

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

    assert speculation(arguments) == "STANDALONE"
    assert DraftPlacement.requested() == DraftPlacement(chips=(2,), pes=(0, 8))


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
        _ = speculation(arguments)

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
        _ = speculation(arguments)

    assert error.value.option == DRAFT_PLACEMENT_ENV
    assert error.value.requirement == "requires speculative_algorithm=STANDALONE"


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
@pytest.mark.feature(name="Speculative decoding (ngram, suffix, draft model)")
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


@pytest.mark.feature(name="Context extension past the trained length")
def test_refuses_extension() -> None:
    """The engine refuses a rotary scaling it does not compute before reading a weight."""
    config = AutoConfig.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    ).to_dict()
    config["rope_parameters"] = {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 1000000.0}
    with pytest.raises(ValueError, match='rope_type: found "dynamic"'):
        _ = engine.CausalLM(engine.Checkpoint({"config.json": config}, {}))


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
@pytest.mark.feature(name="Speculative decoding (ngram, suffix, draft model)")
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


@pytest.mark.feature(name="Speculative decoding (ngram, suffix, draft model)")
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
@pytest.mark.feature(name="Speculative decoding (ngram, suffix, draft model)")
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
