import json
from fnmatch import fnmatchcase
from importlib import import_module
from pathlib import Path
from shutil import copyfile, rmtree

import pytest
from tests.integrations.inventory import INVENTORY
from vllm_omni.diffusion.data import OmniDiffusionConfig

from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.diffusion.config import Pipeline
from furiosa_opt_vllm.diffusion.runner import build

REVISION = INVENTORY.revisions["MiniMaxAI/MiniMax-H3"]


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
    ("overrides", "option", "reason"),
    [
        ({"revision": "main"}, "revision", f"requires revision={REVISION}"),
        (
            {"parallel_config": {"tensor_parallel_size": 2}},
            "parallel_config",
            "drives every chip of a pipeline from one Omni worker",
        ),
        ({"enable_sleep_mode": True}, "enable_sleep_mode", "serves no pipeline in sleep mode"),
        (
            {"diffusion_offload_config": {"mode": "module", "components": ["dit"]}},
            "diffusion_offload_config",
            "streams the text encoder itself and keeps every other weight on the device",
        ),
        (
            {"quantization_config": "fp8"},
            "quantization_config",
            "loads a pipeline in its checkpoint's precision",
        ),
        ({"lora_path": "test-org/adapter"}, "lora_path", "applies no LoRA to a pipeline"),
        (
            {"cache_backend": "cache_dit"},
            "cache_backend",
            "caches denoising steps only with cache_backend=tea_cache",
        ),
        ({"enforce_eager": False}, "enforce_eager", "requires enforce_eager=True"),
    ],
    ids=["revision", "workers", "sleep", "offload", "quantization", "lora", "cache", "eager"],
)
def test_refuses_remote_options_before_weights(
    remote_checkpoint: tuple[Path, Path, list[str]],
    overrides: dict[str, object],
    option: str,
    reason: str,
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
    with pytest.raises(Refused) as refused:
        build(od_config=config)
    assert (refused.value.option, refused.value.requirement) == (option, reason)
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
    assert Pipeline.served(config).directory() == snapshot / "FL2VA"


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
    source = Pipeline.served(config)
    assert source.config().configs == source.open().configs
    first, second = moving_checkpoint
    assert (first / "FL2VA/fetched").read_text() == first.name
    assert not (second / "FL2VA/fetched").exists()
    assert config.model == "test-org/checkpoint" and config.revision == revision


def test_reopens_a_removed_pipeline_with_its_own_error(
    moving_checkpoint: tuple[Path, Path],
) -> None:
    """A local pipeline unmounted since its first open is a missing file, not a repository."""
    snapshot, _ = moving_checkpoint
    source = Pipeline.served(
        OmniDiffusionConfig(model=str(snapshot), model_class_name="MiniMaxH3Pipeline")
    )
    _ = source.open()
    rmtree(snapshot)
    with pytest.raises(OSError, match="No such file"):
        _ = source.open()


CHECKPOINT_CODE = """
from pathlib import Path

from safetensors.torch import load_file
from torch import nn


class Pretrained(nn.Linear):
    devices = []

    @classmethod
    def from_pretrained(cls, path):
        built = cls(3, 2)
        built.load_state_dict(load_file(Path(path) / "model.safetensors"), assign=True)
        cls.devices.append(built.weight.device.type)
        return built


class Vae(Pretrained):
    pass
"""


def test_builds_checkpoint_code_without_its_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A component that checkpoint code loads is built from the shapes of its stored tensors; past
    the build, the class loads their values as before."""
    import torch
    from safetensors.torch import save_file

    from furiosa_opt_vllm.diffusion import runner

    folder = tmp_path / "video_vae"
    folder.mkdir()
    _ = (folder / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "code.Vae"}}))
    save_file({"weight": torch.ones(2, 3), "bias": torch.ones(2)}, folder / "model.safetensors")
    _ = (tmp_path / "checkpoint_code.py").write_text(CHECKPOINT_CODE)
    monkeypatch.syspath_prepend(tmp_path)
    vae = import_module("checkpoint_code").Vae
    monkeypatch.setattr(runner, "get_class_from_dynamic_module", lambda *_: vae)
    monkeypatch.setattr(runner, "initialize_model", lambda _: vae.from_pretrained(str(folder)))
    config = OmniDiffusionConfig(model="test-org/checkpoint", trust_remote_code=True)
    built = runner.construct(config, tmp_path, ["video_vae"])
    assert isinstance(built, vae) and not [*built.parameters()]
    assert torch.equal(vae.from_pretrained(str(folder)).weight, torch.ones(2, 3))
    assert vae.devices == ["meta", "cpu"]
    assert "from_pretrained" not in vars(vae), "the inherited loader is inherited again"


def test_text_encoder_refuses_media() -> None:
    """The engine's text encoder takes token IDs alone, so images are never dropped."""
    import torch
    from torch import nn

    from furiosa_opt_vllm.diffusion.runner import TextEncoder

    # The refusal precedes any use of the component or its device.
    encoder = TextEncoder(nn.Identity(), nn.Identity(), None)
    with pytest.raises(NotImplementedError, match="image and video inputs are not served"):
        _ = encoder.encode_ids(torch.tensor([3, 4]), pixel_values=torch.zeros(1))


@pytest.mark.parametrize("dtype", ["bfloat16", "float32", "int32"])
def test_torch_shares_engine_memory(dtype: str) -> None:
    """PyTorch reads and writes a host tensor's own memory, in the engine's dtype."""
    import torch

    import furiosa_opt_models as engine

    values = torch.tensor([[1, -2], [3, 4]], dtype=getattr(torch, dtype))
    host = engine.Tensor.from_dlpack(values)
    shared = torch.from_dlpack(host)
    assert shared.dtype == values.dtype and torch.equal(shared, values)
    shared[:] = -values
    with pytest.raises(BufferError, match="Python holds a writable export"):
        _ = host.numpy()
    del shared
    assert host.numpy().tolist() == [[-1, 2], [-3, -4]]
