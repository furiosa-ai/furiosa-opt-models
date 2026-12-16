import asyncio
import json
from fnmatch import fnmatchcase
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import pytest
from vllm_omni.diffusion.data import OmniDiffusionConfig

from furiosa_opt_vllm.omni.components import construct
from furiosa_opt_vllm.omni.pipeline import build, directory, fetch


@pytest.mark.feature("Speech generation")
@pytest.mark.parametrize("task", ["CustomVoice", "VoiceDesign"])
def test_talker_prompt_refuses_unsupported_tasks_before_preparation(task: str) -> None:
    from furiosa_opt_vllm.omni.talker import Prompts

    prompts = Prompts.__new__(Prompts)
    with pytest.raises(NotImplementedError, match="Base"):
        prompts.build({"task_type": task})


@pytest.mark.feature("Speech generation")
@pytest.mark.parametrize("model_type", ["custom_voice", "voice_design"])
def test_talker_prompt_refuses_unsupported_checkpoint_modes(model_type: str) -> None:
    from furiosa_opt_vllm.omni.talker import Prompts

    config = SimpleNamespace(hf_config=SimpleNamespace(tts_model_type=model_type))
    with pytest.raises(NotImplementedError, match="supports only Base"):
        Prompts(config, "", object(), object())


@pytest.mark.feature("Speech generation")
def test_reference_codec_rows_respect_the_native_frame_block() -> None:
    """The engine's frame_rows contract accepts at most sixteen frames per call."""
    import torch

    from furiosa_opt_vllm.omni.talker import Prompts

    batches: list[int] = []

    def frame_rows(frames: list[list[int]], texts: list[torch.Tensor]) -> torch.Tensor:
        assert len(frames) == len(texts) <= 16
        batches.append(len(frames))
        return torch.cat([text + sum(frame) for frame, text in zip(frames, texts, strict=True)])

    prompts = Prompts.__new__(Prompts)
    prompts.speaker = SimpleNamespace(frame_rows=frame_rows)
    frames = [[index] * 16 for index in range(74)]
    texts = [torch.tensor([[float(index)]]) for index in range(74)]
    rows = prompts._summed(frames, texts)

    assert batches == [16, 16, 16, 16, 10]
    assert [row.item() for row in rows] == [17 * index for index in range(74)]


@pytest.mark.feature("Speech generation")
@pytest.mark.filterwarnings(
    "ignore:`vllm.entrypoints.openai.api_server` is deprecated.*:DeprecationWarning"
)
@pytest.mark.filterwarnings("ignore:'audioop' is deprecated.*:DeprecationWarning")
@pytest.mark.filterwarnings("ignore::DeprecationWarning:vllm_omni\\..*")
def test_speech_endpoint_admits_its_local_seed_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omni's actual speech preparation adds seed metadata before platform admission."""
    from vllm.sampling_params import SamplingParams
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
    from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech

    from furiosa_opt_vllm.admission import Refused
    from furiosa_opt_vllm.omni.platform import Platform
    from furiosa_opt_vllm.omni.talker import Sampler
    from furiosa_opt_vllm.platform import FuriosaPlatform

    captured: list[SamplingParams] = []

    def generate(*, sampling_params_list: list[SamplingParams], **arguments: object) -> None:
        captured.extend(sampling_params_list)

    async def prepare(*arguments: object) -> SimpleNamespace:
        return SimpleNamespace(
            prompt={"prompt": "A short test sentence."},
            tts_params={"task_type": ["Base"]},
            model_type="Base",
            warmup_artifact_key=None,
            output_policy=None,
        )

    adapter = SimpleNamespace(
        normalize=lambda request: None,
        validate=lambda request: None,
        build=prepare,
        apply_sampling_overrides=lambda params, *arguments: params,
    )
    serving = SimpleNamespace(
        engine_client=SimpleNamespace(
            errored=False,
            default_sampling_params_list=[
                SamplingParams(temperature=0.9, top_k=50, repetition_penalty=1.05)
            ],
            generate=generate,
        ),
        model_config=SimpleNamespace(async_chunk=False),
        _tts_model_type="qwen3_tts",
        _is_tts=True,
        _get_tts_adapter=lambda: adapter,
        _validate_speech_sample_rate=lambda request: None,
        _track_ref_audio_artifact_warmup=lambda *arguments, **keywords: None,
        _tts_x_vector_only=lambda params: False,
        _speech_output_policies={},
    )
    request = OpenAICreateSpeechRequest(
        model="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        input="A short test sentence.",
        task_type="Base",
        seed=17,
    )
    asyncio.run(OmniOpenAIServingSpeech._prepare_speech_generation(serving, request))
    (params,) = captured
    assert params.seed == 17 and params.extra_args == {"tts_local_seed": 17}
    assert (params.temperature, params.top_k, params.repetition_penalty) == (0.9, 50, 1.05)
    assert Sampler.of(params, eos=2150).generator.initial_seed() == 17
    monkeypatch.setattr(FuriosaPlatform, "host_sampled", False)
    inputs = {"type": "tokens", "prompt_token_ids": [1]}
    with pytest.raises(Refused, match="greedy decoding"):
        FuriosaPlatform.validate_request(inputs, params)
    Platform.get_omni_ar_worker_cls()
    FuriosaPlatform.validate_request(inputs, params)
    params.extra_args["tts_local_seed"] = 18
    with pytest.raises(Refused, match="greedy decoding"):
        FuriosaPlatform.validate_request(inputs, params)
    params.extra_args = {"unknown_logit_control": 1}
    with pytest.raises(Refused, match="greedy decoding"):
        FuriosaPlatform.validate_request(inputs, params)


@pytest.mark.feature("Speech generation")
def test_talker_worker_publishes_sampling_support_in_the_api_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting the score-sampling talker admits its parameters before any worker starts."""
    from vllm.sampling_params import SamplingParams

    from furiosa_opt_vllm.admission import Refused
    from furiosa_opt_vllm.omni.platform import Platform
    from furiosa_opt_vllm.platform import FuriosaPlatform

    monkeypatch.setattr(FuriosaPlatform, "host_sampled", False)
    inputs = {"type": "tokens", "prompt_token_ids": [1]}
    params = SamplingParams(temperature=0.9, top_k=50, repetition_penalty=1.05)
    with pytest.raises(Refused, match="greedy decoding"):
        FuriosaPlatform.validate_request(inputs, params)

    assert Platform.get_omni_ar_worker_cls() == "furiosa_opt_vllm.omni.talker.Worker"
    FuriosaPlatform.validate_request(inputs, params)
    with pytest.raises(Refused, match="without logprobs"):
        FuriosaPlatform.validate_request(inputs, SamplingParams(temperature=0.9, logprobs=1))


@pytest.fixture
def remote_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, list[str]]:
    """Replace only Hub transfer; keep framework configuration, resolution and engine parsing."""
    import huggingface_hub.constants
    from vllm_omni.model_executor.model_loader import weight_utils

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", False)

    repository = tmp_path / "repository"
    snapshot = tmp_path / "hub" / "snapshots" / "test-revision"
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
        assert revision == "test-revision"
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
            "revision": "test-revision",
            "enforce_eager": True,
            **overrides,
        }
    )
    with pytest.raises(NotImplementedError) as refused:
        build(od_config=config)
    assert str(refused.value) == reason
    _, _, transferred = remote_checkpoint
    assert transferred  # Resolution may fetch metadata, but must never fetch weights.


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
        revision="test-revision",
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


@pytest.fixture
def transformer_kwargs() -> dict[str, object]:
    """A small Omni-shaped call that needs no checkpoint or device."""
    import torch

    def rows(values: list[int]) -> dict[str, torch.Tensor]:
        return {"position_ids": torch.tensor(values, dtype=torch.int64)}

    return {
        "x": torch.zeros(1, 4, 96, dtype=torch.float32),
        "audio_x": torch.zeros(1, 4, 32, dtype=torch.float32),
        "img_position_ids": torch.arange(12, dtype=torch.float64).view(1, 3, 4).transpose(1, 2),
        "prompt_embeds": torch.ones(1, 5120, dtype=torch.bfloat16),
        "unique_timesteps": torch.tensor([0.25, 0.75], dtype=torch.float32),
        "inverse_indices": torch.tensor([1, 0, 0, 1], dtype=torch.int64),
        "token_tags": torch.tensor([0, 2, 1, 0], dtype=torch.int64),
        "update_mask": torch.tensor([False], dtype=torch.bool),
        "img_pos_info": rows([0]),
        "audio_pos_info": rows([1]),
        "text_pos_info": rows([2]),
        "img_pos_for_infer_output_info": rows([0]),
        "packed_seq_params": {
            "num_requests": 1,
            "cu_seqlens_q": torch.tensor([0, 3, 4], dtype=torch.int32),
            "max_seqlen_q": 3,
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": torch.tensor([0, 1, 1], dtype=torch.int32),
            "max_seqlen_q": 1,
        },
        "video_token_layout": {"video_spans": [], "latent_grid": (37, 24, 42), "prefix_len": 0},
    }


def test_transformer_converts_omni_metadata_to_typed_operands(
    transformer_kwargs: dict[str, object],
) -> None:
    import torch

    from furiosa_opt_vllm.omni.transformer import transformer_inputs

    inputs = transformer_inputs(**transformer_kwargs)
    assert inputs["times"] == (0.75, 0.25)
    assert inputs["bounds"] == [0, 3, 4]
    assert (inputs["video_rows"], inputs["audio_rows"], inputs["text_rows"]) == ([0], [1], [2])
    assert inputs["selected_video"] == [0]
    assert inputs["video_mask"] == [False]
    assert inputs["audio_mask"] == [True]
    assert inputs["prompt"].dtype == "bfloat16"
    assert inputs["video"].shape == [4, 96]
    assert inputs["audio"].shape == [4, 32]
    assert inputs["positions"].numpy().tolist() == [
        [0.0, 4.0, 8.0],
        [1.0, 5.0, 9.0],
        [2.0, 6.0, 10.0],
        [3.0, 7.0, 11.0],
    ]
    transformer_kwargs["update_audio_mask"] = torch.tensor([False], dtype=torch.bool)
    assert transformer_inputs(**transformer_kwargs)["audio_mask"] == [False]
    transformer_kwargs["skip_mask_out_condition"] = True
    overridden = transformer_inputs(**transformer_kwargs)
    assert (overridden["video_mask"], overridden["audio_mask"]) == ([True], [True])


def test_transformer_refuses_invalid_omni_metadata(transformer_kwargs: dict[str, object]) -> None:
    import torch

    from furiosa_opt_vllm.omni.transformer import transformer_inputs

    for change, message in [
        ({"inverse_indices": torch.tensor([2, 0, 0, 1])}, "inverse_indices must select finite"),
        ({"token_tags": torch.tensor([2, 2, 1, 0])}, "requires video/audio tags"),
        ({"update_mask": torch.zeros(2, dtype=torch.bool)}, "update mask must cover selected rows"),
        ({"rope_table": object()}, "prepared rope_table is unsupported"),
        (
            {"video_token_layout": {"video_spans": [{}, {}]}},
            "reference video spans are unsupported",
        ),
    ]:
        with pytest.raises(ValueError, match=message):
            _ = transformer_inputs(**(transformer_kwargs | change))
