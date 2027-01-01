"""The options a server of a paged cache takes where its command line leaves vLLM's defaults."""

from __future__ import annotations

from pathlib import Path

import pytest
from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.config.kv_transfer import KVTransferConfig
from vllm.engine.arg_utils import EngineArgs

from furiosa_opt_vllm.config import Burst, Section
from furiosa_opt_vllm.decoder import config as decoder_config
from furiosa_opt_vllm.decoder.config import offloading
from furiosa_opt_vllm.decoder.config.offloading import CONNECTOR, CONNECTOR_MODULE

pytestmark = pytest.mark.usefixtures("platform_env", "host")

GB = 10**9


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A host of eight chips on two memory nodes, 150 GB free on the first and 250 GB on the
    second, and no memory limit; the root of its files."""
    root = tmp_path / "host"
    for name in ("devices", "chips", "pci", "nodes", "cgroup"):
        (root / name).mkdir(parents=True)
    for chip in range(8):
        (root / "devices" / f"npu{chip}mgmt").touch()
        management = root / "chips" / f"rngd!npu{chip}mgmt"
        management.mkdir()
        _ = (management / "busname").write_text(f"bus{chip}\n")
        (root / "pci" / f"bus{chip}").mkdir()
        _ = (root / "pci" / f"bus{chip}" / "numa_node").write_text(f"{chip // 4}\n")
    for node, free in enumerate((150, 250)):
        (root / "nodes" / f"node{node}").mkdir()
        _ = (root / "nodes" / f"node{node}" / "meminfo").write_text(
            f"Node {node} MemFree: {free * GB // 1024} kB\nNode {node} HugePages_Total: 0\n"
        )
    _ = (root / "meminfo").write_text(f"MemFree: {400 * GB // 1024} kB\n")
    for name, path in (
        ("DEVICES", "devices"),
        ("CHIPS", "chips"),
        ("PCI", "pci"),
        ("NODES", "nodes"),
        ("CGROUP", "cgroup"),
        ("MEMINFO", "meminfo"),
    ):
        monkeypatch.setattr(offloading, name, root / path)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(root / "cache"))
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", ",".join(map(str, range(8))))
    return root


def config(checkpoint: Path, preset: str | None, **options: object) -> VllmConfig:
    """The configuration vLLM builds of a server of `preset`, or of both sides, with `options`."""
    if preset is not None:
        options["kv_transfer_config"] = KVTransferConfig(
            kv_connector=CONNECTOR,
            kv_connector_module_path=CONNECTOR_MODULE,
            kv_role="kv_both",
            kv_connector_extra_config={"preset": preset},
        )
    return EngineArgs(
        model=str(checkpoint),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        **options,  # pyright: ignore[reportArgumentType]
    ).create_engine_config()


@pytest.mark.parametrize(
    ("preset", "batched", "retention", "section"),
    [
        ("prefill", 16384, 1024, {"cap": "always"}),
        (
            "decode",
            4096,
            0,
            {
                "floor": 0,
                "holder": 2,
                "replace": 2,
                "tails": True,
                "burst": Burst(active=2, period=9, waiting=48),
            },
        ),
    ],
)
def test_fills_each_side_of_a_split(
    preset: str, batched: int, retention: int, section: dict[str, object], served: Path, host: Path
) -> None:
    """A prefill and a decode server that set only their preset take its limits and options, and
    meet in one shared disk tier under their host tiers."""
    filled = config(
        served, preset, max_num_batched_tokens=SchedulerConfig.DEFAULT_MAX_NUM_BATCHED_TOKENS
    )

    assert filled.scheduler_config.max_num_batched_tokens == batched
    assert filled.scheduler_config.max_num_seqs == 2000
    assert filled.scheduler_config.max_num_inflight_kv_loads == (32 if preset == "prefill" else 16)
    assert filled.scheduler_config.max_async_kv_loads_per_step == (16 if preset == "prefill" else 4)
    assert filled.cache_config.gpu_memory_utilization == 0.955
    assert filled.cache_config.prefix_cache_retention_interval == retention
    assert filled.cache_config.block_size == 16
    assert Section.parse(filled) == Section(
        eviction="resume",
        collect="young",
        **section,  # pyright: ignore[reportArgumentType]
    )
    assert filled.kv_transfer_config is not None
    extra = filled.kv_transfer_config.kv_connector_extra_config
    (root,) = (host / "cache" / "furiosa" / "kv").iterdir()
    assert extra["secondary_tiers"] == [{"type": "fs", "root_dir": str(root), "shared": True}]
    assert extra["spec_name"] == "TieringOffloadingSpec"
    assert extra["cpu_bytes_to_use"] == offloading.tier(1) > 0


def test_keeps_given_options(served: Path) -> None:
    """A server keeps each option its command line sets."""
    given = config(
        served,
        "decode",
        max_num_batched_tokens=3000,
        max_num_seqs=64,
        max_num_inflight_kv_loads=5,
        max_async_kv_loads_per_step=3,
        gpu_memory_utilization=0.5,
        prefix_cache_retention_interval=2048,
        additional_config={"furiosa": {"floor": 8, "eviction": "lru"}},
        kv_offloading_size=3,
    )

    assert given.scheduler_config.max_num_batched_tokens == 3000
    assert given.scheduler_config.max_num_seqs == 64
    assert given.scheduler_config.max_num_inflight_kv_loads == 5
    assert given.scheduler_config.max_async_kv_loads_per_step == 3
    assert given.cache_config.gpu_memory_utilization == 0.5
    assert given.cache_config.prefix_cache_retention_interval == 2048
    section = Section.parse(given)
    assert (section.floor, section.eviction, section.tails) == (8, "lru", True)
    assert given.kv_transfer_config is not None
    assert given.kv_transfer_config.kv_connector_extra_config["cpu_bytes_to_use"] == 3 << 30


def test_holds_a_request_for_each_decode_row(served: Path) -> None:
    """A decode server whose step runs more rows than the default requests holds as many."""
    wide = config(served, "decode", max_num_batched_tokens=6144, max_num_scheduled_tokens=6144)
    assert wide.scheduler_config.max_num_seqs == 6144


def test_leaves_a_server_of_neither(served: Path) -> None:
    """A server of no preset and one attention type keeps vLLM's limits and offloads nothing."""
    plain = config(served, None)
    assert plain.kv_transfer_config is None
    assert plain.scheduler_config.max_num_seqs < 2000
    assert plain.cache_config.prefix_cache_retention_interval == 0
    assert Section.parse(plain) == Section()


@pytest.mark.parametrize(
    ("options", "offloads"),
    [({}, True), ({"enable_sleep_mode": True}, False), ({"enable_prefix_caching": False}, False)],
    ids=["hybrid", "sleep", "no-prefix-cache"],
)
def test_offloads_a_hybrid_cache_where_the_platform_admits_it(
    options: dict[str, object], offloads: bool, served: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hybrid cache takes a host tier unasked, except beside an option that refuses one."""
    monkeypatch.setattr(ModelConfig, "is_hybrid", True)
    filled = config(served, None, **options)
    assert (filled.kv_transfer_config is not None) is offloads
    assert filled.scheduler_config.max_num_seqs == 2000


@pytest.mark.parametrize(
    ("chips", "limit", "size"),
    [
        # 150 GB of the first node past 50 GB and the pinned memory.
        ("0,1,2,3", "max", 98),
        # 250 GB of the second, whose share exceeds no cap.
        ("4,5,6,7", "max", 198),
        # Half of both nodes' 400 GB past 50 GB each.
        ("2,3,4,5", "max", 149),
        # A container's 100 GB, 10 of them taken, past 50 GB.
        ("4,5,6,7", str(100 * GB), 38),
        ("0,1,2,3", str(40 * GB), 0),
    ],
)
def test_sizes_the_host_tier_by_its_chips_nodes(
    chips: str, limit: str, size: int, host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A server of four chips takes their nodes' free memory in the share it holds of the nodes'
    chips, within its container's limit."""
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", chips)
    _ = (host / "cgroup" / "memory.max").write_text(f"{limit}\n")
    _ = (host / "cgroup" / "memory.current").write_text(f"{10 * GB}\n")
    assert offloading.tier(4) == size * GB


def test_shares_the_hosts_memory_where_no_node_is_named(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chips on no named node take their share of the whole host's free memory."""
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "0,1")
    for path in (host / "pci").glob("*/numa_node"):
        _ = path.write_text("-1\n")
    assert offloading.tier(2) == (400 * GB - 100 * GB - 2 * offloading.PINNED) * 2 // 8 // GB * GB


@pytest.mark.parametrize(
    ("available", "asked", "expected"),
    [
        ((4096, 16384), 16384, 16384),
        ((4096, 8192), 16384, 8192),
        ((4096,), 16384, 4096),
        ((4096, 8192, 32768), 16384, 32768),
        ((4096, 8192), None, 4096),
    ],
    ids=["exact", "narrower-prefill", "single-width", "wider-available", "decode-default"],
)
def test_root_selects_widest_rows_up_to_requested(
    available: tuple[int, ...],
    asked: int | None,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`root` selects the widest implementation at or below `rows` when no exact match exists."""
    from types import SimpleNamespace
    from typing import cast

    import furiosa_opt_models as engine

    def fake_causal(_stored: object, **kwargs: object) -> object:
        requested = cast("int | None", kwargs.get("rows"))
        for width in available:
            if requested is None or width >= requested:
                return SimpleNamespace(spec=SimpleNamespace(rows=width))
        raise NotImplementedError(f"no implementation holds {requested} rows")

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise NotImplementedError("unused root")

    monkeypatch.setattr(engine, "CausalLM", fake_causal)
    monkeypatch.setattr(engine, "Decoder", refuse)
    monkeypatch.setattr(engine, "Classifier", refuse)

    loads: decoder_config.Options = {"chips": 8}
    if asked is not None:
        loads["rows"] = asked
    chosen = decoder_config.root(cast("engine.Checkpoint", object()), loads)
    assert chosen.spec.rows == expected
