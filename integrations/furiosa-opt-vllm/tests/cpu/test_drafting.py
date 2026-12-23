"""Admission of a draft model: the mask token a parallel draft model reads, and the cache
rollback a draft model needs. The engine's `DraftSession` tests cover the drafts themselves."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from huggingface_hub import hf_hub_download
from integrations.conftest import INVENTORY
from test_vllm_platform import refused
from transformers import BambaConfig, MambaConfig, PretrainedConfig
from vllm.config import LoadConfig, ModelConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

import furiosa_opt_engine as engine
from furiosa_opt_vllm import admission
from furiosa_opt_vllm.additional import Section
from furiosa_opt_vllm.admission import Draft, Refused, speculative

TARGET: Final = "Qwen/Qwen3-0.6B"
PARALLEL: Final = "amd/PARD-Qwen3-0.6B"
VOCABULARY: Final = 151936


def parallel_draft(directory: Path, settings: dict[str, object]) -> EngineArgs:
    """The target drafted in parallel by the parallel draft model's config with `settings` over
    its mask token, saved in `directory`."""
    config = json.loads(
        Path(
            hf_hub_download(PARALLEL, "config.json", revision=INVENTORY.revisions[PARALLEL])
        ).read_text()
    )
    del config["pard_token"]
    (directory / "config.json").write_text(json.dumps(config | settings))
    return EngineArgs(
        model=TARGET,
        revision=INVENTORY.revisions[TARGET],
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={
            "method": "draft_model",
            "model": str(directory),
            "num_speculative_tokens": 3,
            "parallel_drafting": True,
        },
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "settings",
    [
        {"pard_token": VOCABULARY},
        {"pard_token": -1},
        {"ptd_token_id": VOCABULARY + 7},
        {"pard_token": True},
        {},
    ],
    ids=["past-vocabulary", "negative", "ptd-past-vocabulary", "bool", "none"],
)
def test_refuses_mask_outside_vocabulary(tmp_path: Path, settings: dict[str, object]) -> None:
    """The engine reads no token ID, so startup refuses parallel drafting unless the draft config
    names a mask token in the draft vocabulary, before any weight loads."""
    error: Refused = refused(parallel_draft(tmp_path, settings))
    assert error.option == "speculative_config.parallel_drafting"
    assert "draft vocabulary" in error.requirement
    if settings:
        assert repr(next(iter(settings.values()))) in error.requirement


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "recurrent",
    [
        BambaConfig(architectures=["BambaForCausalLM"], vocab_size=VOCABULARY),
        MambaConfig(architectures=["MambaForCausalLM"], vocab_size=VOCABULARY),
    ],
    ids=["hybrid", "recurrent"],
)
def test_refuses_recurrent_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recurrent: PretrainedConfig
) -> None:
    """This proposer rewrites attention blocks but has no recurrent-state snapshot path."""
    recurrent.save_pretrained(tmp_path)
    read: list[str] = []

    # An engine that serves every architecture reads each checkpoint it is asked about.
    def serves(
        _model: ModelConfig,
        _load: LoadConfig,
        option: str,
        _build: Callable[[engine.Checkpoint], object],
    ) -> None:
        read.append(option)

    monkeypatch.setattr(admission, "verify_checkpoint", serves)
    error = refused(
        EngineArgs(
            model=TARGET,
            revision=INVENTORY.revisions[TARGET],
            dtype="bfloat16",
            skip_tokenizer_init=True,
            speculative_config={
                "method": "draft_model",
                "model": str(tmp_path),
                "num_speculative_tokens": 3,
            },
        )
    )
    assert (error.option, error.requirement) == (
        "speculative_config.model",
        "speculative decoding requires an attention-cache rollback path; recurrent-state rollback "
        + "is unsupported",
    )
    assert "speculative_config.model" not in read


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "settings",
    [
        {"pard_token": 151670},
        {"ptd_token_id": 151671},
        {"mask_token_id": 151672},
        {"mask_token_id": None, "pard_token": 151670},
        {"mask_token_id": 151672, "pard_token": 151670},
        {"pard_token": 151670, "ptd_token_id": 151671},
        {"dflash_config": {"mask_token_id": 151673}, "mask_token_id": 151672},
        {"dflash_config": {"block_size": 16}, "pard_token": 151670},
        {"dspark_noise_token_id": 151674, "pard_token": 151670},
        {"mask_token_id": 151672, "dspark_noise_token_id": 151674},
    ],
    ids=[
        "pard",
        "ptd",
        "mask",
        "mask-none",
        "mask-first",
        "pard-first",
        "dflash-first",
        "dflash-without-mask",
        "dspark-first",
        "mask-before-dspark",
    ],
)
def test_reads_upstream_mask_token(tmp_path: Path, settings: dict[str, object]) -> None:
    """Parallel drafting reads the mask token vLLM's own proposer reads of the draft config."""
    config = parallel_draft(tmp_path, settings).create_engine_config()
    draft = speculative(config, Section.parse(config))
    assert isinstance(draft, Draft)
    assert config.speculative_config is not None
    upstream = SpecDecodeBaseProposer.__new__(SpecDecodeBaseProposer)
    upstream.draft_model_config = config.speculative_config.draft_model_config
    upstream.pass_hidden_states_to_model = False
    _ = getattr(upstream, "_init_parallel_drafting_params")()  # noqa: B009
    assert draft.mask == upstream.parallel_drafting_token_id
