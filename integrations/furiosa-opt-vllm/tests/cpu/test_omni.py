import json
from fnmatch import fnmatchcase
from pathlib import Path
from shutil import copyfile

import pytest
from integrations.conftest import Inventory
from vllm_omni.diffusion.data import OmniDiffusionConfig

from furiosa_opt_vllm.diffusion.adapter import construct
from furiosa_opt_vllm.diffusion.pipeline import build, directory, fetch

REVISION = Inventory.load().revisions["MiniMaxAI/MiniMax-H3"]


@pytest.fixture
def remote_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, list[str]]:
    """Replace only Hub transfer; keep framework configuration, resolution and engine parsing."""
    import huggingface_hub.constants
    from vllm_omni.model_executor.model_loader import weight_utils

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)

    repository = tmp_path / "repository"
    snapshot = tmp_path / "hub" / "snapshots" / REVISION
    files = {
        "model_index.json": json.dumps({"_class_name": "MiniMaxH3ModularPipeline"}),
        "modular_model_index.json": json.dumps({"_class_name": "MiniMaxH3ModularPipeline"}),
        "FL2VA/model_index.json": json.dumps({"_class_name": "MiniMaxH3Pipeline"}),
        "Ref2VA/model_index.json": json.dumps({"_class_name": "MiniMaxH3Pipeline"}),
        "FL2VA/transformer/model.safetensors.index.json": json.dumps(
            {"weight_map": {"weight": "model-00001-of-00001.safetensors"}}
        ),
        "FL2VA/transformer/model-00001-of-00001.safetensors": "unfetched weights",
    }
    for name, content in files.items():
        path = repository / name
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(content)
    transferred: list[str] = []

    def download(
        repo_id: str,
        *,
        allow_patterns: str | list[str],
        ignore_patterns: str | list[str] | None = None,
        revision: str | None = None,
        **_: object,
    ) -> str:
        assert repo_id == "test-org/checkpoint"
        assert revision == REVISION
        allowed = [allow_patterns] if isinstance(allow_patterns, str) else allow_patterns
        ignored = [ignore_patterns] if isinstance(ignore_patterns, str) else ignore_patterns or []
        snapshot.mkdir(parents=True, exist_ok=True)
        for source in repository.rglob("*"):
            if not source.is_file():
                continue
            name = source.relative_to(repository).as_posix()
            if not any(fnmatchcase(name, pattern) for pattern in allowed) or any(
                fnmatchcase(name, pattern) for pattern in ignored
            ):
                continue
            assert name.endswith(".json") and not name.endswith(".safetensors.index.json"), (
                f"refused load attempted bulk transfer: {name}"
            )
            destination = snapshot / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            _ = copyfile(source, destination)
            transferred.append(name)
        return str(snapshot)

    monkeypatch.setattr(weight_utils, "snapshot_download", download)
    return repository, snapshot, transferred


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        (
            {"parallel_config": {"tensor_parallel_size": 2}},
            "one Omni worker drives the H3 pipeline's four RNGD chips",
        ),
        ({"enable_sleep_mode": True}, "H3 pipeline sleep/wake is not implemented"),
        (
            {"diffusion_offload_config": {"mode": "module", "components": ["dit"]}},
            "the H3 engine owns encoder streaming and resident decoder weights",
        ),
        (
            {"quantization_config": "fp8"},
            "H3 loads its checkpoint precision without LoRA adapters",
        ),
        (
            {"lora_path": "test-org/adapter"},
            "H3 loads its checkpoint precision without LoRA adapters",
        ),
        (
            {"cache_backend": "cache_dit"},
            "H3 cache backend 'cache_dit' is not implemented",
        ),
        ({"enforce_eager": False}, "the H3 engine requires enforce_eager=True"),
    ],
    ids=["workers", "sleep", "offload", "quantization", "lora", "cache", "eager"],
)
def test_refuses_remote_options_before_weights(
    remote_checkpoint: tuple[Path, Path, list[str]], overrides: dict[str, object], reason: str
) -> None:
    config = OmniDiffusionConfig(
        **{
            "model": "test-org/checkpoint",
            "model_class_name": "MiniMaxH3Pipeline",
            "revision": REVISION,
            "enforce_eager": True,
            **overrides,
        }
    )
    with pytest.raises(NotImplementedError) as refused:
        build(od_config=config)
    assert str(refused.value) == reason
    _, _, transferred = remote_checkpoint
    assert not transferred  # Startup refusals must precede even metadata downloads.


@pytest.mark.parametrize("model_class", ["FluxPipeline", "MiniMaxH3Pipeline"])
@pytest.mark.parametrize("cached_index", [False, True], ids=["empty-cache", "partial-cache"])
def test_preserves_remote_architecture_refusal(
    remote_checkpoint: tuple[Path, Path, list[str]], model_class: str, cached_index: bool
) -> None:
    repository, snapshot, transferred = remote_checkpoint
    if cached_index:
        index = "FL2VA/transformer/model.safetensors.index.json"
        target = snapshot / index
        target.parent.mkdir(parents=True)
        _ = copyfile(repository / index, target)
    # Both a root pipeline and a framework-resolved partition must keep the engine's reason.
    for name in ("model_index.json", "FL2VA/model_index.json"):
        _ = (repository / name).write_text(json.dumps({"_class_name": "FluxPipeline"}))
    config = OmniDiffusionConfig(
        model="test-org/checkpoint",
        model_class_name=model_class,
        revision=REVISION,
        enforce_eager=True,
    )
    with pytest.raises(NotImplementedError) as refused:
        build(od_config=config)
    assert str(refused.value) == "FluxPipeline: unsupported, no model of this kind is implemented"
    assert transferred


def test_refuses_pipelines(tmp_path: Path) -> None:
    """vLLM-Omni's load of a diffusion pipeline is refused before a weight is read, with the
    engine's reason, which names the pipeline's architecture."""
    _ = (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "FluxPipeline"}))
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="FluxPipeline")
    with pytest.raises(NotImplementedError) as refused:
        build(od_config=config)
    assert str(refused.value) == "FluxPipeline: unsupported, no model of this kind is implemented"


@pytest.fixture
def moving_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The remote ref moves from A to B after metadata resolves; pinned commits stay fixed."""
    import huggingface_hub.constants
    from vllm_omni.model_executor.model_loader import weight_utils

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)

    snapshots = {commit: tmp_path / "snapshots" / commit for commit in ("a" * 40, "b" * 40)}
    for snapshot in snapshots.values():
        (snapshot / "FL2VA").mkdir(parents=True)
        for name, pipeline in {
            "model_index.json": "MiniMaxH3ModularPipeline",
            "modular_model_index.json": "MiniMaxH3ModularPipeline",
            "FL2VA/model_index.json": "MiniMaxH3Pipeline",
        }.items():
            _ = (snapshot / name).write_text(json.dumps({"_class_name": pipeline}))
    head = "a" * 40

    def download(
        repo_id: str,
        *,
        allow_patterns: str | list[str],
        revision: str | None = None,
        **_kwargs: object,
    ) -> str:
        nonlocal head
        assert repo_id == "test-org/checkpoint"
        snapshot = snapshots.get(revision or "", snapshots[head])
        head = "b" * 40
        if allow_patterns != ["*.json"]:
            _ = (snapshot / "FL2VA" / "fetched").write_text(snapshot.name)
        return str(snapshot)

    monkeypatch.setattr(weight_utils, "snapshot_download", download)
    return snapshots["a" * 40], snapshots["b" * 40]


@pytest.mark.parametrize("selected", ["", "FL2VA"], ids=["repository", "partition"])
def test_selects_the_partition_of_a_local_snapshot(
    moving_checkpoint: tuple[Path, Path], selected: str
) -> None:
    snapshot, _ = moving_checkpoint
    config = OmniDiffusionConfig(
        model=str(snapshot / selected), model_class_name="MiniMaxH3Pipeline", task_type="t2va"
    )
    assert directory(config) == snapshot / "FL2VA"


@pytest.mark.parametrize("revision", [None, "main", "release", "a" * 40])
def test_downloads_weights_from_the_preflight_snapshot(
    moving_checkpoint: tuple[Path, Path], revision: str | None
) -> None:
    config = OmniDiffusionConfig(
        model="test-org/checkpoint",
        model_class_name="MiniMaxH3Pipeline",
        revision=revision,
        enforce_eager=True,
    )
    path = directory(config)
    fetch(config, path)
    first, second = moving_checkpoint
    assert (first / "FL2VA/fetched").read_text() == first.name
    assert not (second / "FL2VA/fetched").exists()
    assert config.model == "test-org/checkpoint" and config.revision == revision


def test_text_encoder_refuses_media(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine's text encoder takes device token IDs alone, so images are never dropped."""
    import torch
    from torch import nn

    import furiosa_opt_models as engine
    from furiosa_opt_vllm.diffusion.adapter import TextEncoderAdapter

    device = object()
    rows = torch.tensor([[1.5, -2.0]], dtype=torch.bfloat16)
    real_from_dlpack = engine.Tensor.from_dlpack

    class FakeTensor:
        def __init__(self, value: torch.Tensor, *, on: object | None = None) -> None:
            self.value = value
            self.on = on

        def to_device(self, target: object) -> "FakeTensor":
            return FakeTensor(self.value.clone(), on=target)

        def to_host(self, target: object) -> engine.Tensor[engine.host.Dram]:
            assert self.on is target
            return real_from_dlpack(self.value)

    monkeypatch.setattr(engine.Tensor, "from_dlpack", staticmethod(FakeTensor))

    class Component:
        def forward(self, npu: object, tokens: FakeTensor) -> FakeTensor:
            assert npu is device and tokens.on is device
            assert tokens.value.dtype == torch.int32 and tokens.value.tolist() == [3, 4]
            return FakeTensor(rows, on=npu)

    encoder = TextEncoderAdapter(Component(), nn.Identity(), device)
    ids = torch.tensor([3, 4])
    encoded = encoder.encode_ids(ids, pixel_values=None)
    assert isinstance(encoded, torch.Tensor) and torch.equal(encoded, rows)
    with pytest.raises(NotImplementedError, match="image and video inputs are not served"):
        _ = encoder.encode_ids(ids, pixel_values=rows)


@pytest.mark.parametrize("dtype", ["bfloat16", "float32", "int32"])
def test_torch_shares_engine_memory(dtype: str) -> None:
    """PyTorch reads and writes a host tensor's own memory, in the engine's dtype."""
    import torch

    import furiosa_opt_models as engine

    values = torch.tensor([[1, -2], [3, 4]], dtype=getattr(torch, dtype))
    host = engine.Tensor.from_dlpack(values)
    shared = torch.from_dlpack(host)
    assert shared.dtype == values.dtype and torch.equal(shared, values)
    _ = shared.neg_()
    assert host.numpy().tolist() == [[-1, 2], [-3, -4]]
    memoryview(host).cast("B")[:] = bytes(values.nbytes)
    assert not shared.any()


@pytest.mark.parametrize("revision", [None, "main", "release", "a" * 40])
def test_framework_uses_the_preflight_snapshot(
    moving_checkpoint: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    revision: str | None,
) -> None:
    from torch import nn

    from furiosa_opt_vllm.diffusion import adapter

    config = OmniDiffusionConfig(
        model="test-org/checkpoint",
        model_class_name="MiniMaxH3Pipeline",
        revision=revision,
        enforce_eager=True,
    )
    loaded: list[Path] = []

    def initialize(resolved: OmniDiffusionConfig) -> nn.Module:
        assert resolved.model is not None
        loaded.append(Path(resolved.model))
        return nn.Identity()

    monkeypatch.setattr(adapter, "initialize_model", initialize)
    _ = construct(config, directory(config), [])
    first, _ = moving_checkpoint
    assert loaded == [first / "FL2VA"]
    assert config.model == "test-org/checkpoint" and config.revision == revision


def test_chunked_video_uses_engine_backed_full_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch
    from torch import nn

    import furiosa_opt_models as engine
    from furiosa_opt_vllm.diffusion.adapter import ModuleDiscovery, compose

    device = object()
    real_from_dlpack = engine.Tensor.from_dlpack

    class FakeTensor:
        def __init__(self, value: torch.Tensor, *, on: object | None = None) -> None:
            self.value = value
            self.on = on

        def to_device(self, target: object) -> "FakeTensor":
            return FakeTensor(self.value.clone(), on=target)

        def to_host(self, target: object) -> engine.Tensor[engine.host.Dram]:
            assert self.on is target
            return real_from_dlpack(self.value)

    monkeypatch.setattr(engine.Tensor, "from_dlpack", staticmethod(FakeTensor))

    class Component:
        def forward(self, npu: object, latents: FakeTensor) -> FakeTensor:
            assert npu is device and latents.on is device
            return FakeTensor(torch.full((1, 3, 20, 2, 2), 0.5), on=npu)

    class Wrapper(nn.Module):
        chunk_value_range = (0.0, 1.0)

        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()

        def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
            return self.model.decode_base(z).clamp(0, 1)

        def decode_with_chunks(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("unweighted skeleton chunk loop executed")

    pipeline = nn.Module()
    pipeline.video_vae = wrapper = Wrapper()
    component = Component()
    monkeypatch.setattr(
        ModuleDiscovery,
        "discover",
        lambda _: SimpleNamespace(
            dit_names=[],
            dits=[],
            encoder_names=[],
            encoders=[],
            vae_names=["video_vae"],
            vaes=[wrapper],
        ),
    )
    compose(pipeline, {"video_vae": component}, device)
    chunks: list[torch.Tensor] = []
    pipeline.video_vae.decode_with_chunks(torch.zeros(1), on_chunk=chunks.append)
    assert pipeline.video_vae.model.component is component
    assert pipeline.video_vae.chunk_value_range == (0.0, 1.0)
    assert [chunk.shape for chunk in chunks] == [(1, 3, 17, 2, 2), (1, 3, 3, 2, 2)]
    frames = torch.cat(chunks, dim=2)
    torch.testing.assert_close(frames, torch.full_like(frames, 0.5))

    def fail(_chunk: torch.Tensor) -> None:
        raise LookupError("consumer failed")

    with pytest.raises(LookupError, match="consumer failed"):
        pipeline.video_vae.decode_with_chunks(torch.zeros(1), on_chunk=fail)
