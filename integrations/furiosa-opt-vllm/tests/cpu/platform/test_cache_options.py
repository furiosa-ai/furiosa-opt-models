"""Startup names each cache and offloading option the plugin does not serve."""

from pathlib import Path
from typing import TypedDict

import pytest
from support import refusal, refused
from transformers import BambaConfig
from vllm.config import KVTransferConfig
from vllm.config.cache import CacheDType, KVOffloadingBackend
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.engine.arg_utils import EngineArgs

from furiosa_opt_vllm.decoder.cache import offload


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="FP8 KV cache", when="unsupported")
@pytest.mark.parametrize("dtype", ["fp8", "fp8_e4m3"])
def test_refuses_unserved_cache(dtype: CacheDType, served: Path) -> None:
    """Startup refuses a cache dtype the engine does not cache the model in, with the engine's
    reason, before the engine core starts."""
    arguments = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, kv_cache_dtype=dtype
    )
    assert refusal(arguments) == "model"


@pytest.fixture
def hybrid(tmp_path: Path, platform_env: None) -> Path:
    """The configuration of a hybrid attention and Mamba-2 checkpoint, without its weights."""
    BambaConfig(architectures=["BambaForCausalLM"]).save_pretrained(tmp_path)
    return tmp_path


def test_refuses_hits(hybrid: Path) -> None:
    """A prefix match unit lets a hybrid prefix hit end inside a block, which needs a block copy."""
    arguments = EngineArgs(
        model=str(hybrid), dtype="bfloat16", enable_prefix_caching=True, prefix_match_unit=16
    )
    assert refusal(arguments) == "prefix_match_unit"


def test_refuses_recurrent_models(hybrid: Path) -> None:
    """The speculative path has no rollback path for recurrent-state updates."""
    arguments = EngineArgs(
        model=str(hybrid),
        dtype="bfloat16",
        speculative_config={"method": "ngram", "num_speculative_tokens": 3},
    )
    assert refusal(arguments) == "speculative_config"


@pytest.mark.feature(name="KV cache offloading")
def test_refuses_offloading_recurrent_state(hybrid: Path) -> None:
    """Offloading moves the attention cache the engine holds, not the state vLLM holds."""
    arguments = EngineArgs(model=str(hybrid), dtype="bfloat16", kv_offloading_size=1)
    refusal = refused(arguments)
    assert (refusal.option, refusal.requirement) == (
        "kv_offloading_size",
        "offloads the attention cache of a decoder, not recurrent state or encoder memory",
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="KV cache offloading")
def test_refuses_simple_offloading(served: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM's simple CPU offloading connector copies through CUDA tensors."""
    monkeypatch.setenv("VLLM_USE_SIMPLE_KV_OFFLOAD", "1")
    arguments = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, kv_offloading_size=1
    )
    refusal = refused(arguments)
    assert (refusal.option, refusal.requirement) == (
        "VLLM_USE_SIMPLE_KV_OFFLOAD",
        "offloads through RNGDOffloadingConnector, so it serves no VLLM_USE_SIMPLE_KV_OFFLOAD=1",
    )


class Offloading(TypedDict, total=False):
    kv_offloading_size: float
    kv_offloading_backend: KVOffloadingBackend
    kv_transfer_config: KVTransferConfig
    tensor_parallel_size: int
    data_parallel_size: int
    enable_sleep_mode: bool


def extra(**options: object) -> KVTransferConfig:
    """A transfer config that only adds offloading options to `--kv-offloading-size`."""
    return KVTransferConfig(kv_connector_extra_config=options)


def connector(name: str, module: str | None = None) -> KVTransferConfig:
    """A transfer config naming the connector `name`, from `module` if set, with a host tier of
    1 GiB."""
    return KVTransferConfig(
        kv_connector=name,
        kv_connector_module_path=module,
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 30},
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("settings", "options"),
    [
        (Offloading(kv_offloading_size=1), {}),
        (
            Offloading(kv_offloading_size=1, kv_transfer_config=extra(blocks_per_chunk=2)),
            {"blocks_per_chunk": 2},
        ),
        (Offloading(kv_transfer_config=connector("RNGDOffloadingConnector", offload.__name__)), {}),
    ],
    ids=["size", "size-and-options", "connector"],
)
@pytest.mark.feature(name="KV cache offloading")
def test_offloads_through_the_rngd_connector(
    settings: Offloading, options: dict[str, object], served: Path
) -> None:
    """`--kv-offloading-size` alone, or with offloading options, makes vLLM's factory build the
    plugin's connector over a host tier of that many GiB, as naming the connector does."""
    arguments = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, **settings
    )
    transfer = arguments.create_engine_config().kv_transfer_config
    assert transfer is not None
    assert KVConnectorFactory.get_connector_class(transfer) is offload.RNGDOffloadingConnector
    assert transfer.kv_connector_extra_config == {"cpu_bytes_to_use": 1 << 30, **options}


# The refusals that name a single worker's ranks.
RANKS = "{}: vLLM awaits each rank; one worker drives all chips"


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize(
    ("settings", "option", "requirement"),
    [
        (
            Offloading(kv_offloading_size=1, kv_offloading_backend="lmcache"),
            "kv_offloading_backend",
            "offloads the KV cache with kv_offloading_backend=native",
        ),
        (
            Offloading(kv_transfer_config=connector("OffloadingConnector")),
            "kv_transfer_config",
            "offloads through RNGDOffloadingConnector, which --kv-offloading-size selects: "
            + "vLLM's OffloadingConnector copies through CUDA streams",
        ),
        (
            Offloading(
                kv_transfer_config=connector("RNGDOffloadingConnector", "example.offloading")
            ),
            "kv_transfer_config",
            "serves no KV connector but RNGDOffloadingConnector, which --kv-offloading-size "
            + "selects",
        ),
        (
            Offloading(
                kv_offloading_size=1, kv_transfer_config=extra(spec_name="TieringOffloadingSpec")
            ),
            "kv_connector_extra_config",
            "keeps offloaded blocks in host memory by vLLM's CPUOffloadingSpec, so it takes no "
            + "other spec_name or spec_module_path",
        ),
        (
            Offloading(kv_offloading_size=1, kv_transfer_config=extra(canonical_layout=True)),
            "kv_connector_extra_config",
            "keeps offloaded blocks in the device's order, so it takes no canonical_layout",
        ),
        (
            Offloading(
                kv_offloading_size=1,
                kv_transfer_config=KVTransferConfig(kv_load_failure_policy="recompute"),
            ),
            "kv_load_failure_policy",
            "stops the engine when an offloaded block fails to copy: kv_load_failure_policy=fail",
        ),
        (
            Offloading(kv_offloading_size=1, tensor_parallel_size=2),
            "tensor_parallel_size",
            RANKS.format("offloads at tensor_parallel_size=1"),
        ),
        (
            Offloading(kv_offloading_size=1, data_parallel_size=2),
            "data_parallel_size",
            "offloads at data_parallel_size=1: vLLM ranks each replica's worker among all replicas",
        ),
        (
            Offloading(kv_offloading_size=1, enable_sleep_mode=True),
            "enable_sleep_mode",
            "offloads the KV cache without sleep mode, which frees the cache its host tier copies",
        ),
    ],
    ids=[
        "lmcache",
        "vllm-connector",
        "module",
        "tiering",
        "canonical",
        "recompute",
        "tp",
        "dp",
        "sleep",
    ],
)
@pytest.mark.feature(name="KV cache offloading")
def test_refuses_offloading(
    settings: Offloading, option: str, requirement: str, served: Path
) -> None:
    """Startup refuses the offloading settings the plugin's connector cannot serve on the device,
    naming the option and the reason."""
    arguments = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, **settings
    )
    refusal = refused(arguments)
    assert (refusal.option, refusal.requirement) == (option, requirement)
