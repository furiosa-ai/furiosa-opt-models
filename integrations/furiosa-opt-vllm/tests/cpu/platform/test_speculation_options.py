"""Startup names each speculative option the plugin does not serve."""

from pathlib import Path
from typing import TypedDict

import pytest
from support import refusal
from vllm.config import DeviceConfig, LoadConfig, VllmConfig
from vllm.config.cache import CacheDType
from vllm.config.speculative import DraftSampleMethod, RejectionSampleMethod, SpeculativeMethod
from vllm.engine.arg_utils import EngineArgs

from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.config import Placement, Section
from furiosa_opt_vllm.decoder.speculative import Draft
from furiosa_opt_vllm.platform import Platform


class Overrides(TypedDict, total=False):
    """The speculative settings a case sets beside its method and draft count."""

    rejection_sample_method: RejectionSampleMethod
    synthetic_acceptance_length: float
    enable_adaptive_verification: bool
    suffix_decoding_corpus_tokens: int
    draft_sample_method: DraftSampleMethod
    kv_cache_dtype: CacheDType
    draft_load_config: LoadConfig


# Each case is a configuration vLLM serves, which the plugin refuses.
@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("method", "settings", "option"),
    [
        (
            "ngram",
            Overrides(rejection_sample_method="block"),
            "speculative_config.rejection_sample_method",
        ),
        (
            "ngram",
            Overrides(rejection_sample_method="synthetic", synthetic_acceptance_length=2.0),
            "speculative_config.rejection_sample_method",
        ),
        (
            "ngram",
            Overrides(enable_adaptive_verification=True),
            "speculative_config.enable_adaptive_verification",
        ),
        (
            "suffix",
            Overrides(suffix_decoding_corpus_tokens=1024),
            "speculative_config.suffix_decoding_corpus_tokens",
        ),
        ("ngram_gpu", Overrides(), "speculative_config.method"),
    ],
)
def test_refuses_unserved_speculation(
    method: SpeculativeMethod, settings: Overrides, option: str, served: Path
) -> None:
    """Startup refuses a speculative setting the plugin would not honor and names its option."""
    arguments = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={"method": method, "num_speculative_tokens": 3, **settings},
    )
    assert refusal(arguments) == option


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("option", ["return_sampling_mask", "enable_trace_replay"])
def test_refuses_with_speculation(option: str, served: Path) -> None:
    """Rejection reports no sampling masks and replays no trace."""
    masks = option == "return_sampling_mask"
    arguments = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        logprobs_mode="processed_logprobs" if masks else "raw_logprobs",
        return_sampling_mask=masks,
        enable_trace_replay=not masks,
        speculative_config={"method": "ngram", "num_speculative_tokens": 3},
    )
    assert refusal(arguments) == option


def drafting(checkpoint: Path, settings: Overrides) -> EngineArgs:
    """vLLM's arguments of the configuration saved in `checkpoint`, which drafts for itself with
    `settings`; the target's `/target` download directory is no draft's own."""
    return EngineArgs(
        model=str(checkpoint),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        download_dir="/target",
        speculative_config={
            "method": "draft_model",
            "model": str(checkpoint),
            "num_speculative_tokens": 3,
            **settings,
        },
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("settings", "option"),
    [
        (
            Overrides(draft_sample_method="probabilistic"),
            "speculative_config.draft_sample_method",
        ),
        (Overrides(kv_cache_dtype="fp8_e5m2"), "speculative_config.kv_cache_dtype"),
        # vLLM accepts this alias, but the engine rejects FP8 KV for its BF16-only decoder.
        (Overrides(kv_cache_dtype="fp8"), "speculative_config.model"),
        (
            Overrides(draft_load_config=LoadConfig(load_format="safetensors")),
            "speculative_config.draft_load_config",
        ),
    ],
)
def test_refuses_drafting(settings: Overrides, option: str, served: Path) -> None:
    """Startup refuses a draft model setting the drafter would not honor and names its option."""
    assert refusal(drafting(served, settings)) == option


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("settings", "dtype", "directory"),
    [
        (
            Overrides(
                kv_cache_dtype="bfloat16", draft_load_config=LoadConfig(download_dir="/draft")
            ),
            "bfloat16",
            "/draft",
        ),
        (Overrides(), None, "/target"),
    ],
    ids=["own", "target"],
)
def test_inherits_settings(
    settings: Overrides, dtype: str | None, directory: str, served: Path
) -> None:
    """A draft model takes its own cache dtype and download directory, else the target's."""
    config = drafting(served, settings).create_engine_config()
    assert config.speculative_config is not None
    draft = Draft.parse(config, config.speculative_config)
    assert (draft.cache_dtype, draft.download_dir) == (dtype, directory)


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    "placement",
    [
        {"chips": [], "pes": [0, 8]},
        {"chips": [1, 1], "pes": [0, 8]},
        {"chips": [True], "pes": [0, 8]},
        {"chips": [1], "pes": [4, 2]},
        {"chips": [256], "pes": [0, 8]},
        {"chips": [1], "pes": [0, 256]},
        {"chips": [1], "pes": [0, 9]},
    ],
)
def test_refuses_bad_placement(placement: dict[str, list[int]]) -> None:
    """Admission refuses a draft placement without distinct chips or with an empty PE range."""
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    config.additional_config = {"furiosa": {"draft_placement": placement}}
    with pytest.raises(Refused) as error:
        Platform.check_and_update_config(config)
    assert error.value.option == "additional_config.furiosa"


@pytest.mark.usefixtures("platform_env")
def test_keeps_given_placement(served: Path) -> None:
    """The plugin's section keeps a draft placement's chips in rank order and its PE range."""
    arguments = drafting(served, Overrides())
    arguments.additional_config = {"furiosa": {"draft_placement": {"chips": [3, 1], "pes": [2, 6]}}}
    placement = Section.parse(arguments.create_engine_config()).draft_placement
    assert placement == Placement(chips=(3, 1), pes=(2, 6))
