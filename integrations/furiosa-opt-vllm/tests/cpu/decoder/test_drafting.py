"""Admission of a draft model: the mask token a parallel draft model reads, and the cache
rollback a draft model needs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest
from huggingface_hub import hf_hub_download
from support import refused
from tests.integrations.inventory import INVENTORY
from transformers import BambaConfig, MambaConfig, PretrainedConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id

from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder.speculative import Draft, speculative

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
    ],
    ids=["past-vocabulary", "negative", "ptd-past-vocabulary", "bool"],
)
def test_refuses_mask_outside_vocabulary(tmp_path: Path, settings: dict[str, object]) -> None:
    """The engine reads no token ID, so startup refuses a draft config that names a mask token
    outside the draft vocabulary, before any weight loads."""
    error: Refused = refused(parallel_draft(tmp_path, settings))
    assert error.option == "speculative_config.model"
    assert "draft vocabulary" in error.requirement
    assert repr(next(iter(settings.values()))) in error.requirement


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("settings", "options"),
    [
        ({}, {}),
        ({"pard_token": 151670}, {"parallel_drafting": False}),
        ({"pard_token": VOCABULARY}, {"parallel_drafting": False}),
    ],
    ids=["no-mask", "refused-mask", "refused-mask-past-vocabulary"],
)
def test_drafts_in_sequence(
    tmp_path: Path, settings: dict[str, object], options: dict[str, object]
) -> None:
    """A draft model whose config names no mask token, or whose user turns parallel drafting off,
    drafts each position from the one before."""
    args = parallel_draft(tmp_path, settings)
    assert args.speculative_config is not None
    args.speculative_config |= options
    draft = speculative(args.create_engine_config())
    assert isinstance(draft, Draft)
    assert draft.mask is None


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "recurrent",
    [
        BambaConfig(architectures=["BambaForCausalLM"], vocab_size=VOCABULARY),
        MambaConfig(architectures=["MambaForCausalLM"], vocab_size=VOCABULARY),
    ],
    ids=["hybrid", "recurrent"],
)
def test_refuses_recurrent_draft(tmp_path: Path, recurrent: PretrainedConfig) -> None:
    """This proposer rewrites attention blocks but has no recurrent-state snapshot path."""
    recurrent.save_pretrained(tmp_path)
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
    """Parallel drafting reads the mask token vLLM's own speculators read of the draft config."""
    config = parallel_draft(tmp_path, settings).create_engine_config()
    draft = speculative(config)
    assert isinstance(draft, Draft)
    assert config.speculative_config is not None
    upstream = config.speculative_config.draft_model_config.hf_config
    assert draft.mask == get_parallel_drafting_token_id(upstream)
