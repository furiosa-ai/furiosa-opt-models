import json
from fnmatch import fnmatchcase
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY, Mock

import numpy as np
import pytest
import torch
from integrations.conftest import Inventory
from integrations.diffusion import canonical_video, capture_requests
from transformers import T5Tokenizer
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt

from furiosa_opt_vllm.omni.components import construct
from furiosa_opt_vllm.omni.pipeline import build, directory, fetch
from furiosa_opt_vllm.omni.wan import WanPipeline


@pytest.fixture(autouse=True)
def _typed_request_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    capture_requests(monkeypatch)


REVISION = Inventory.load().revisions["MiniMaxAI/MiniMax-H3"]


def remote_config(model_class: str, overrides: dict[str, object]) -> OmniDiffusionConfig:
    return OmniDiffusionConfig.from_kwargs(
        model="test-org/checkpoint",
        model_class_name=model_class,
        revision=REVISION,
        **{"enforce_eager": True, **overrides},
    )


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
        "model_index.json": json.dumps({"_class_name": "MiniMaxH3Pipeline"}),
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


@pytest.mark.parametrize("model_class", ["FluxPipeline", "MiniMaxH3Pipeline", "WanPipeline"])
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
    assert str(refused.value) == "FluxPipeline: unsupported, no model type is implemented"
    assert transferred


def test_refuses_pipelines(tmp_path: Path) -> None:
    """vLLM-Omni's load of a diffusion pipeline is refused before a weight is read, with the
    engine's reason, which names the pipeline's architecture."""
    _ = (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "FluxPipeline"}))
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="FluxPipeline")
    with pytest.raises(NotImplementedError) as refused:
        build(od_config=config)
    assert str(refused.value) == "FluxPipeline: unsupported, no model type is implemented"


@pytest.fixture
def moving_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The remote ref moves from A to B after metadata resolves; pinned commits stay fixed."""
    import huggingface_hub.constants
    from vllm_omni.model_executor.model_loader import weight_utils

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)

    snapshots = {commit: tmp_path / "snapshots" / commit for commit in ("a" * 40, "b" * 40)}
    for snapshot in snapshots.values():
        (snapshot / "FL2VA").mkdir(parents=True)
        for path in (snapshot, snapshot / "FL2VA"):
            _ = (path / "model_index.json").write_text(
                json.dumps({"_class_name": "MiniMaxH3Pipeline"})
            )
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


@pytest.mark.parametrize("revision", [None, "main", "release", "a" * 40])
def test_framework_uses_the_preflight_snapshot(
    moving_checkpoint: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    revision: str | None,
) -> None:
    from torch import nn
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
        resolve_minimax_h3_diffusion_model_path,
    )

    from furiosa_opt_vllm.omni import components

    config = OmniDiffusionConfig(
        model="test-org/checkpoint",
        model_class_name="MiniMaxH3Pipeline",
        revision=revision,
        enforce_eager=True,
    )
    loaded: list[Path] = []

    def initialize(resolved: OmniDiffusionConfig) -> nn.Module:
        assert resolved.model is not None
        loaded.append(
            Path(
                resolve_minimax_h3_diffusion_model_path(
                    resolved.model, resolved.revision, resolved.task_type
                )
            )
        )
        return nn.Identity()

    monkeypatch.setattr(components, "initialize_model", initialize)
    _ = construct(config, directory(config), [])
    first, _ = moving_checkpoint
    assert loaded == [first / "FL2VA"]
    assert config.model == "test-org/checkpoint" and config.revision == revision


def test_chunked_video_uses_engine_backed_full_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import numpy as np
    import torch
    from torch import nn

    from furiosa_opt_vllm.omni.components import ModuleDiscovery, compose

    class Component:
        def prepare(self, *_args: object, **_kwargs: object) -> "Component":
            return self

        def forward(self) -> "Component":
            return self

        def to_host(self) -> np.ndarray:
            return np.full((1, 3, 20, 2, 2), 0.5, dtype=np.float32)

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
    compose(pipeline, {"video_vae": component})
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


@pytest.mark.parametrize(
    ("boundary_ratio", "overrides", "reason"),
    [
        (None, {"max_num_seqs": 4}, "--max-num-seqs 1"),
        (None, {"parallel_config": {"text_encoder_tp_size": 2}}, "text_encoder_tp_size=1"),
        (None, {"parallel_config": {"vae_patch_parallel_size": 2}}, "vae_patch_parallel_size=1"),
        (
            None,
            {"parallel_config": {"vae_parallel_mode": "spatial_shard_height"}},
            "vae_parallel_mode",
        ),
        (None, {"step_execution": True}, "without step execution"),
        (None, {"boundary_ratio": 0.875}, "single-transformer"),
        (None, {"flow_shift": 5.0}, "flow_shift=3"),
        (0.875, {"boundary_ratio": 0.5}, "boundary_ratio=0.875"),
        (0.875, {"flow_shift": 3.0}, "flow_shift=12"),
        (
            0.875,
            {"boundary_ratio": 0.875, "model_loaded": {"transformer_2": False}},
            "transformer_2",
        ),
        (None, {"model_loaded": {"text_encoder": False}}, "text encoder"),
        (None, {"enable_prompt_embed_cache": True}, "does not cache prompt embeddings"),
        (None, {"diffusion_attention_config": {"default": "FLASH_ATTN"}}, "attention overrides"),
        (
            None,
            {"diffusion_attention_config": {"per_role": {"cross": "SAGE_ATTN"}}},
            "attention overrides",
        ),
        (None, {"diffusion_kv_cache_dtype": "fp8"}, "KV cache quantization"),
        (None, {"diffusion_kv_cache_skip_steps": "0-2"}, "KV cache quantization"),
        (None, {"diffusion_kv_cache_skip_layers": "1"}, "KV cache quantization"),
        (None, {"omni_kv_config": {"need_recv_cache": True}}, "transferred KV caches"),
        (None, {"cache_backend": "tea_cache"}, "Wan cache backend 'tea_cache'"),
        (None, {"dtype": torch.float16}, "bfloat16"),
    ],
)
def test_refuses_wan_options_before_weights(
    remote_checkpoint: tuple[Path, Path, list[str]],
    boundary_ratio: float | None,
    overrides: dict[str, object],
    reason: str,
) -> None:
    repository, _, transferred = remote_checkpoint
    index: dict[str, object] = {"_class_name": "WanPipeline"}
    if boundary_ratio is not None:
        index["transformer_2"] = ["diffusers", "WanTransformer3DModel"]
        index["boundary_ratio"] = boundary_ratio
    _ = (repository / "model_index.json").write_text(json.dumps(index))
    config = remote_config("WanPipeline", overrides)
    with pytest.raises(NotImplementedError, match=reason):
        _ = build(od_config=config)
    assert "model_index.json" in transferred


def wan(boundary_ratio: float | None = None) -> tuple[WanPipeline, Mock]:
    """Use a small real T5 vocabulary and replace only the native generation call."""
    import furiosa_opt_engine as engine

    tokenizer = T5Tokenizer(
        vocab=[
            ("<pad>", 0.0),
            ("</s>", 0.0),
            ("<unk>", 0.0),
            ("▁red", 0.0),
            ("▁blue", 0.0),
            ("▁&amp;amp;", 0.0),
        ],
        extra_ids=0,
    )
    owner = Mock(
        spec=engine.diffusion.Pipeline, profile=engine.diffusion.Model.wan(boundary_ratio).profile
    )
    return WanPipeline(cast(engine.diffusion.Pipeline, owner), tokenizer), owner.generate


def test_wan_prompt_pair_noise_and_video(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion import cancellation
    from vllm_omni.diffusion.postprocess.device_reduction import (
        prepare_diffusion_media_for_transport,
    )
    from vllm_omni.diffusion.postprocess.media import finalize_diffusion_media

    check_cancellation = Mock()
    monkeypatch.setattr(cancellation, "check_request_cancellation", check_cancellation)
    pipeline, generate = wan()
    params = OmniDiffusionSamplingParams(
        width=832,
        height=480,
        num_frames=9,
        num_inference_steps=20,
        guidance_scale=5.0,
        extra_args={
            "sample_solver": "unipc",
            "flow_shift": 3.0,
            "video_codec_options": {"preset": "fast"},
        },
        generator=torch.Generator().manual_seed(0),
    )
    # Omni's Wan prompt cleaning collapses whitespace and preserves literal HTML entities.
    prompt = OmniTextPrompt(prompt=" red\t &amp;amp; red ", negative_prompt=" blue\nblue ")
    request = OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id="short")
    # A small RGB crop makes channel order and double denormalization observable.
    rgb = np.linspace(-1, 1, 9 * 2 * 4 * 3, dtype=np.float32).reshape(9, 2, 4, 3)
    generate.return_value = SimpleNamespace(video=canonical_video(rgb))
    [output] = pipeline.forward(DiffusionRequestBatch([request]))
    accepted = generate.call_args.args[0]
    assert accepted.kind == "wan"
    positive, negative, noise = accepted.args
    assert positive == [3, 5, 3, 1] and negative == [4, 4, 1]
    assert accepted.kwargs == {"num_frames": 9, "num_inference_steps": 20}
    assert generate.call_args.kwargs == {"checkpoint": ANY}
    checkpoint = generate.call_args.kwargs["checkpoint"]
    assert callable(checkpoint)
    check_cancellation.assert_called_once_with()
    cancelled = LookupError("request cancelled")
    check_cancellation.side_effect = cancelled
    with pytest.raises(LookupError) as caught:
        checkpoint(1, 20)
    assert caught.value is cancelled
    assert check_cancellation.call_count == 2
    expected = torch.randn(
        (1, 16, 3, 60, 104), generator=torch.Generator().manual_seed(0), dtype=torch.float32
    )
    assert noise.flags.c_contiguous and noise.dtype == np.float32
    assert np.array_equal(noise, expected[0].numpy())
    assert output.media is not None
    media = prepare_diffusion_media_for_transport(
        output.media,
        od_config=OmniDiffusionConfig(model_class_name="WanPipeline"),
        sampling_params=params,
    )
    result = finalize_diffusion_media(media, sampling_params=params)
    payload = result["payload"]
    assert isinstance(payload, dict)
    assert np.array_equal(payload["video"], (rgb[None] + 1) / 2)


@pytest.mark.parametrize(
    ("boundary_ratio", "request_id", "params", "frames", "depth", "steps"),
    [
        (None, "default", OmniDiffusionSamplingParams(), 81, 21, 50),
        (0.875, "default", OmniDiffusionSamplingParams(), 81, 21, 40),
        (None, DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionSamplingParams(num_frames=1), 81, 21, 50),
        (None, "first", OmniDiffusionSamplingParams(num_frames=9, num_inference_steps=1), 9, 3, 1),
        (
            None,
            "last",
            OmniDiffusionSamplingParams(num_frames=81, num_inference_steps=128),
            81,
            21,
            128,
        ),
        (
            0.875,
            "explicit",
            OmniDiffusionSamplingParams(
                width=832,
                height=480,
                num_frames=9,
                num_inference_steps=20,
                guidance_scale=4.0,
                guidance_scale_2=3.0,
                boundary_ratio=0.875,
                extra_args={"flow_shift": 12.0},
            ),
            9,
            3,
            20,
        ),
    ],
)
def test_wan_sampling_and_prompt_limits(
    boundary_ratio: float | None,
    request_id: str,
    params: OmniDiffusionSamplingParams,
    frames: int,
    depth: int,
    steps: int,
) -> None:
    pipeline, generate = wan(boundary_ratio)
    params.generator = [torch.Generator().manual_seed(1)]
    prompt = OmniTextPrompt(
        prompt="red blue " * 255 + "red " + "blue blue red " * 30,
        negative_prompt="blue red " * 255 + "blue " + "red red blue " * 30,
    )
    request = OmniDiffusionRequest(prompt, params, request_id)
    generate.return_value = SimpleNamespace(
        video=canonical_video(np.zeros((frames, 1, 1, 3), dtype=np.float32))
    )
    [output] = pipeline.forward(DiffusionRequestBatch([request]))
    assert output.error is None
    accepted = generate.call_args.args[0]
    assert accepted.kind == "wan"
    positive, negative, noise = accepted.args
    assert positive == [3, 4] * 255 + [3, 1]
    assert negative == [4, 3] * 255 + [4, 1]
    assert noise.shape == (16, depth, 60, 104)
    assert accepted.kwargs == {"num_frames": frames, "num_inference_steps": steps}
    assert generate.call_args.kwargs == {"checkpoint": ANY}
    assert callable(generate.call_args.kwargs["checkpoint"])


@pytest.mark.parametrize("boundary_ratio", [None, 0.875])
def test_wan_startup_warmup(boundary_ratio: float | None) -> None:
    pipeline, generate = wan(boundary_ratio)
    params = OmniDiffusionSamplingParams(
        width=512,
        height=512,
        num_frames=1,
        guidance_scale=0.0,
        num_inference_steps=2,
        extra_args={"cfg_text_scale": 1.0, "cfg_img_scale": 1.0},
        generator=torch.Generator().manual_seed(1),
    )
    prompt = OmniTextPrompt(prompt="dummy run")
    request = OmniDiffusionRequest(prompt, params, DUMMY_DIFFUSION_REQUEST_ID)
    generate.return_value = SimpleNamespace(
        video=canonical_video(np.zeros((9, 1, 1, 3), dtype=np.float32))
    )
    [output] = pipeline.forward(DiffusionRequestBatch([request]))
    assert output.error is None
    accepted = generate.call_args.args[0]
    assert accepted.kind == "wan"
    assert accepted.kwargs == {"num_frames": 9, "num_inference_steps": 2}
    assert generate.call_args.kwargs == {"checkpoint": ANY}
    assert callable(generate.call_args.kwargs["checkpoint"])
    assert accepted.args[2].shape == (16, 3, 60, 104)


@pytest.mark.parametrize(
    ("boundary_ratio", "params", "reason"),
    [
        (None, OmniDiffusionSamplingParams(width=848), "832x480"),
        (None, OmniDiffusionSamplingParams(num_frames=17), "9 or 81 frames"),
        (None, OmniDiffusionSamplingParams(num_frames=True), "num_frames must be an integer"),
        (
            None,
            OmniDiffusionSamplingParams(num_frames=cast(int, 1.0)),
            "num_frames must be an integer",
        ),
        (None, OmniDiffusionSamplingParams(num_inference_steps=0), "between 1 and 128"),
        (None, OmniDiffusionSamplingParams(num_inference_steps=129), "between 1 and 128"),
        (None, OmniDiffusionSamplingParams(num_outputs_per_prompt=2), "one output"),
        (None, OmniDiffusionSamplingParams(num_outputs_per_prompt=True), "one output"),
        (None, OmniDiffusionSamplingParams(num_outputs_per_prompt=cast(int, 1.0)), "one output"),
        (None, OmniDiffusionSamplingParams(generator=[]), "one CPU generator"),
        (None, OmniDiffusionSamplingParams(max_sequence_length=256), "max_sequence_length=512"),
        (None, OmniDiffusionSamplingParams(guidance_scale=1.0), "guidance_scale=5"),
        (None, OmniDiffusionSamplingParams(guidance_scale_2=4.0), "second transformer"),
        (None, OmniDiffusionSamplingParams(boundary_ratio=0.875), "second transformer"),
        (None, OmniDiffusionSamplingParams(extra_args={"flow_shift": 5}), "flow_shift=3"),
        (0.875, OmniDiffusionSamplingParams(guidance_scale=5.0), "guidance_scale=4"),
        (0.875, OmniDiffusionSamplingParams(guidance_scale_2=4.0), "guidance_scale_2=3"),
        (0.875, OmniDiffusionSamplingParams(boundary_ratio=0.5), "boundary_ratio=0.875"),
        (0.875, OmniDiffusionSamplingParams(extra_args={"flow_shift": 3}), "flow_shift=12"),
        (None, OmniDiffusionSamplingParams(extra_args={"sample_solver": "euler"}), "UniPC"),
        (None, OmniDiffusionSamplingParams(sigmas=[1.0, 0.0]), "timetable"),
        (None, OmniDiffusionSamplingParams(output_type="latent"), "decoded video"),
        (None, OmniDiffusionSamplingParams(extra_args={"video_path": "ref.mp4"}), "video_path"),
        (None, OmniDiffusionSamplingParams(extra_args={"audio_path": "ref.wav"}), "audio_path"),
        (None, OmniDiffusionSamplingParams(extra_args={"aspect_ratio": "1:1"}), "aspect_ratio"),
        (None, OmniDiffusionSamplingParams(extra_args={"short_edge": 720}), "short_edge"),
        (
            None,
            OmniDiffusionSamplingParams(extra_args={"start_time_seconds": 0.0}),
            "start_time_seconds",
        ),
        (None, OmniDiffusionSamplingParams(extra_args={"sound_duration": 2.0}), "sound_duration"),
        (None, OmniDiffusionSamplingParams(extra_args={"preencode_mp4": True}), "MP4 encoding"),
    ],
)
def test_wan_refuses_unsupported_requests_before_generation(
    boundary_ratio: float | None, params: OmniDiffusionSamplingParams, reason: str
) -> None:
    pipeline, generate = wan(boundary_ratio)
    request = OmniDiffusionRequest(prompt="red", sampling_params=params, request_id="refused")
    [output] = pipeline.forward(DiffusionRequestBatch([request]))
    assert output.error_status_code == 400 and output.error and reason in output.error
    generate.assert_not_called()


@pytest.mark.parametrize(
    "prompt",
    [
        OmniTextPrompt(prompt="red", multi_modal_data={"image": torch.zeros(3, 2, 2)}),
        OmniTextPrompt(prompt="red", additional_information={"negative_prompt_embeds": [1]}),
    ],
)
def test_wan_refuses_conditioned_prompts(prompt: OmniTextPrompt) -> None:
    pipeline, generate = wan()
    request = OmniDiffusionRequest(prompt, OmniDiffusionSamplingParams(), "conditioned")
    [output] = pipeline.forward(DiffusionRequestBatch([request]))
    assert output.error_status_code == 400 and "accepts text" in (output.error or "")
    generate.assert_not_called()
