import asyncio
import json
from fnmatch import fnmatchcase
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import pytest
from integrations.conftest import Inventory
from vllm_omni.diffusion.data import OmniDiffusionConfig

from furiosa_opt_vllm.omni.components import construct
from furiosa_opt_vllm.omni.pipeline import build, directory, fetch

REVISION = Inventory.load().revisions["MiniMaxAI/MiniMax-H3"]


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


def test_sample_first_batch_matches_sampler_first_on_ties_rp_and_eos_mask() -> None:
    from types import SimpleNamespace

    import numpy as np
    import torch

    from furiosa_opt_vllm.omni import talker

    rng = np.random.default_rng(7)
    raw = (
        torch.from_numpy(rng.normal(0.0, 2.0, size=(16, talker.ROWS)).astype(np.float32))
        .to(torch.bfloat16)
        .float()
        .numpy()
    )
    eos = 2150
    for row_idx in range(16):
        kth = float(np.sort(raw[row_idx])[-50])
        raw[row_idx, eos] = kth if row_idx >= 4 else 100.0
        raw[row_idx, 100:112] = kth

    for trial in range(10):
        ref_states, batch_states = [], []
        for idx in range(16):
            hist = [5, 10, 100, 101] if idx >= 4 else ([] if idx < 2 else [5])
            sp_ref = SimpleNamespace(
                temperature=0.9,
                top_k=50,
                top_p=1.0,
                repetition_penalty=1.05,
                min_tokens=2,
                seed=5000 + trial * 16 + idx,
            )
            sp_batch = SimpleNamespace(
                temperature=0.9,
                top_k=50,
                top_p=1.0,
                repetition_penalty=1.05,
                min_tokens=2,
                seed=5000 + trial * 16 + idx,
            )
            s_ref = talker.State(
                f"r{idx}",
                [],
                None,
                [],
                talker.Sampler.of(sp_ref, eos),  # type: ignore[arg-type]
                output_token_ids=list(hist),
                seen_tokens=set(hist),
            )
            s_batch = talker.State(
                f"b{idx}",
                [],
                None,
                [],
                talker.Sampler.of(sp_batch, eos),  # type: ignore[arg-type]
                output_token_ids=list(hist),
                seen_tokens=set(hist),
            )
            ref_states.append(s_ref)
            batch_states.append(s_batch)

        expected = [
            s.sampler.first(torch.from_numpy(raw[i]), s.output_token_ids)
            for i, s in enumerate(ref_states)
        ]
        actual = talker._sample_first_batch(batch_states, raw)
        assert actual == expected
        for idx in range(4):
            assert actual[idx] != eos


def test_eos_runaway_guard_catches_loops_without_false_positives() -> None:
    from types import SimpleNamespace

    import numpy as np

    from furiosa_opt_vllm.omni import talker

    eos = 2150

    def make_state(
        tokens: list[int], *, n_text: int = 12, max_tokens: int = 2048, n_trailing: int = 8
    ) -> talker.State:
        sp = SimpleNamespace(
            temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05, min_tokens=2, seed=11
        )
        return talker.State(
            "req",
            [],
            None,  # type: ignore[arg-type]
            [None] * n_trailing,  # type: ignore[list-item]
            talker.Sampler.of(sp, eos),
            output_token_ids=list(tokens),
            seen_tokens=set(tokens),
            max_tokens=max_tokens,
            target_text_tokens=n_text,
        )

    normal_diverse = [(i * 37) % 1024 for i in range(140)]
    assert not talker._should_force_eos(make_state(normal_diverse))
    assert not talker._needs_eos_inclusion(make_state(normal_diverse))

    short_budget = make_state(
        [(i * 19) % 512 for i in range(15)], n_text=12, max_tokens=16, n_trailing=0
    )
    assert not talker._should_force_eos(short_budget)

    stuck = [(i * 13) % 512 for i in range(50)] + [42] * 20
    assert talker._should_force_eos(make_state(stuck))

    periodic = [(i * 13) % 512 for i in range(30)] + [7, 8, 9, 10] * 12
    assert talker._should_force_eos(make_state(periodic))

    low_entropy = [(i * 13) % 512 for i in range(120)] + [1, 2, 3, 1, 2, 4, 5, 6] * 8
    assert talker._should_force_eos(make_state(low_entropy, n_text=12))

    soft_horizon = make_state([(i * 37) % 1024 for i in range(195)], n_text=12)
    assert talker._needs_eos_inclusion(soft_horizon)
    assert not talker._should_force_eos(soft_horizon)

    logits = np.full((1, talker.ROWS), -10.0, dtype=np.float32)
    logits[0, :50] = 0.0
    logits[0, eos] = 0.0
    logits[0, 50:100] = 0.1
    logits[0, eos] = -0.5
    forced_state = make_state(stuck)
    assert talker._sample_first_batch([forced_state], logits) == [eos]

    budget_edge = make_state([(i * 37) % 1024 for i in range(2047)], n_text=200, max_tokens=2048)
    assert talker._should_force_eos(budget_edge)


def test_voice_prefix_cache_bit_exact_and_lru_eviction() -> None:
    from collections import OrderedDict
    from types import SimpleNamespace

    import torch

    from furiosa_opt_vllm.omni import talker

    hidden = 16

    class FakeSpeaker:
        def __init__(self) -> None:
            self.text_calls = 0
            self.frame_rows_calls = 0
            self.add_calls = 0

        def _row_for(self, seed: int) -> torch.Tensor:
            g = torch.Generator().manual_seed(seed)
            return torch.randn((1, hidden), generator=g, dtype=torch.float32).to(torch.bfloat16)

        def text(self, ids: list[int]) -> torch.Tensor:
            self.text_calls += 1
            return torch.cat([self._row_for(10_000 + tid) for tid in ids], dim=0)

        def codec(self, ids: list[int]) -> torch.Tensor:
            return torch.cat([self._row_for(20_000 + cid) for cid in ids], dim=0)

        def frame_rows(self, frames: list[list[int]], texts: list[torch.Tensor]) -> torch.Tensor:
            self.frame_rows_calls += 1
            out = []
            for frame, txt in zip(frames, texts, strict=True):
                acc = torch.zeros((1, hidden), dtype=torch.float32)
                for g_idx, code in enumerate(frame):
                    acc = acc + self._row_for(30_000 + g_idx * 4096 + code).float()
                out.append(acc.to(torch.bfloat16) + txt.to(torch.bfloat16))
            return torch.cat(out, dim=0)

        def add(self, pairs: list[tuple[torch.Tensor | None, torch.Tensor | None]]) -> torch.Tensor:
            self.add_calls += 1
            out = []
            zero = torch.zeros((1, hidden), dtype=torch.bfloat16)
            for left, right in pairs:
                a = zero if left is None else left
                b = zero if right is None else right
                out.append((a + b).to(torch.bfloat16))
            return torch.cat(out, dim=0)

    class FakeAudio:
        def __init__(self) -> None:
            self.code_calls = 0
            self.emb_calls = 0

        def codes(self, clip: object) -> list[list[int]]:
            self.code_calls += 1
            seed = int(clip)  # type: ignore[arg-type]
            return [[(seed * 7 + r * 3 + g) % 2048 for g in range(16)] for r in range(12)]

        def embedding(self, clip: object) -> torch.Tensor:
            self.emb_calls += 1
            g = torch.Generator().manual_seed(90_000 + int(clip))  # type: ignore[arg-type]
            return torch.randn((1, hidden), generator=g, dtype=torch.float32).to(torch.bfloat16)

    def make_prompts(
        *, disable_cache: bool, max_voices: int = 1024
    ) -> tuple[talker.Prompts, FakeSpeaker]:
        speaker = FakeSpeaker()
        p = object.__new__(talker.Prompts)
        p.config = SimpleNamespace(tts_bos_token_id=1, tts_eos_token_id=2, tts_pad_token_id=3)
        p.talker = SimpleNamespace(
            codec_eos_token_id=2150,
            codec_bos_id=2149,
            codec_think_id=2154,
            codec_nothink_id=2155,
            codec_think_bos_id=2156,
            codec_think_eos_id=2157,
            codec_language_id={"english": 2050},
        )
        p.speaker = speaker  # type: ignore[assignment]
        p.device = None  # type: ignore[assignment]
        p.eos = 2150
        p.audio = FakeAudio()  # type: ignore[assignment]
        p.tokenizer = lambda s: {
            "input_ids": [10, 11, 12] + [100 + (ord(c) % 50) for c in s[:10]] + [20, 21, 22, 23, 24]
        }
        proj = speaker.text([1, 2, 3])
        p.bos, p.text_eos, p.pad = proj[0:1], proj[1:2], proj[2:3]
        p.voices = OrderedDict()
        p.references = OrderedDict()
        p._disable_voice_cache = disable_cache
        p._max_voices = max_voices
        p._max_text_cache = 4096
        p._ref_codec_sums = OrderedDict()
        p._ref_text_ids = OrderedDict()
        p._voice_prefixes = OrderedDict()
        p._text_rows = OrderedDict()
        p._text_table_chunk = 16384
        p._text_table_vocab = 0
        p._text_table_chunks = []
        p._zero_row = None
        p._raw_clips = OrderedDict()
        p._pads = {}
        p._codec_cache = {}
        return p, speaker

    cached_p, cached_spk = make_prompts(disable_cache=False, max_voices=2)
    uncached_p, _ = make_prompts(disable_cache=True)

    info_a1 = {
        "task_type": ["Base"],
        "text": ["Hello world"],
        "ref_text": ["ref alpha"],
        "ref_audio": [1],
        "language": ["English"],
        talker.REF_AUDIO_CACHE_KEY: ["voice-a"],
    }
    info_a2 = dict(info_a1, text=["Different target text!"])

    ref_a1 = uncached_p.build(info_a1)
    ref_a2 = uncached_p.build(info_a2)

    built_a1 = cached_p.build(info_a1, skip_prefix=False)
    assert torch.equal(built_a1.prompt, ref_a1.prompt)
    assert len(built_a1.texts) == len(ref_a1.texts)
    assert all(torch.equal(x, y) for x, y in zip(built_a1.texts, ref_a1.texts, strict=True))
    assert cached_p.peek_prefix_key(info_a2) == built_a1.prefix_key

    frows_before = cached_spk.frame_rows_calls
    built_a2_full = cached_p.build(info_a2, skip_prefix=False)
    built_a2_skip = cached_p.build(info_a2, skip_prefix=True)
    assert cached_spk.frame_rows_calls == frows_before
    assert torch.equal(built_a2_full.prompt, ref_a2.prompt)
    assert torch.equal(built_a2_skip.prompt, ref_a2.prompt[built_a2_skip.prompt_offset :])
    assert built_a2_skip.prompt_len == ref_a2.prompt.shape[0]
    assert uncached_p.peek_prefix_key(info_a1) is None

    info_b = dict(
        info_a1, ref_audio=[2], ref_text=["ref beta"], **{talker.REF_AUDIO_CACHE_KEY: ["voice-b"]}
    )
    info_c = dict(
        info_a1, ref_audio=[3], ref_text=["ref gamma"], **{talker.REF_AUDIO_CACHE_KEY: ["voice-c"]}
    )
    cached_p.build(info_b)
    cached_p.build(info_a2)
    cached_p.build(info_c)
    assert "voice-a" in cached_p.references and "voice-a" in cached_p._ref_codec_sums
    assert "voice-c" in cached_p.references and "voice-c" in cached_p._ref_codec_sums
    assert "voice-b" not in cached_p.references
    assert "voice-b" not in cached_p._ref_codec_sums
    assert all(k[0] != "voice-b" for k in cached_p._voice_prefixes)


def test_audio_async_prestage_and_batch_dedup() -> None:
    import threading
    from collections import OrderedDict
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from furiosa_opt_vllm.omni import talker

    main_tid = threading.get_ident()
    prep_tids: list[int] = []
    mel_tids: list[int] = []

    audio = object.__new__(talker.Audio)
    audio.rate = 24000
    audio.device = None  # type: ignore[assignment]
    audio.resamplers = {}
    audio._resample_lock = threading.Lock()
    audio.last = None
    audio._prep_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-prep")
    audio._mel_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-mel")
    audio._staged_lock = threading.Lock()
    audio._staged = OrderedDict()

    def fake_decode(clip: object) -> np.ndarray:
        prep_tids.append(threading.get_ident())
        return np.ones(1920, dtype=np.float32) * float(clip)  # type: ignore[arg-type]

    def fake_mel(wave: np.ndarray) -> np.ndarray:
        mel_tids.append(threading.get_ident())
        return np.ones((8, 128), dtype=np.float32) * float(wave[0])

    audio._decode_resample = fake_decode  # type: ignore[method-assign]
    audio._mel_np = fake_mel  # type: ignore[method-assign]

    class FakeSpeech:
        def __init__(self) -> None:
            self.calls = 0

        def encode(self, wave: np.ndarray) -> np.ndarray:
            self.calls += 1
            return np.zeros((1, 16), dtype=np.int32)

    class FakeSpkEnc:
        def __init__(self) -> None:
            self.calls = 0

        def embed(self, mel: np.ndarray) -> np.ndarray:
            self.calls += 1
            return mel[0:1]

    audio.speech = FakeSpeech()  # type: ignore[assignment]
    audio.speaker = FakeSpkEnc()  # type: ignore[assignment]

    try:
        audio.prestage(3.0, cache_key="k1", need_emb=True)
        fut = audio.submit_prepare(3.0, need_emb=True, cache_key="k1")
        wave, mel_fut = fut.result()
        codes, emb = audio.encode_prepared(wave, mel_fut, need_codes=True, need_emb=True)
        assert codes == [[0] * 16]
        assert emb is not None
        assert len(prep_tids) == 1 and prep_tids[0] != main_tid
        assert len(mel_tids) == 1 and mel_tids[0] != main_tid
    finally:
        audio._prep_pool.shutdown(wait=True)
        audio._mel_pool.shutdown(wait=True)


def test_router_voice_affinity_and_load_balanced_overflow() -> None:
    from furiosa_opt_vllm.omni.router import Router, extract_voice_key

    body_a = json.dumps({"input": "hi", "ref_audio": "data:audio/wav;base64,AAAA1111"}).encode()
    body_b = json.dumps({"input": "yo", "ref_audio": "data:audio/wav;base64,BBBB2222"}).encode()
    body_spk = json.dumps({"input": "yo", "voice": "Vivian"}).encode()
    body_none = json.dumps({"input": "yo"}).encode()

    key_a = extract_voice_key(body_a)
    key_b = extract_voice_key(body_b)
    assert key_a is not None and key_b is not None and key_a != key_b
    assert extract_voice_key(body_spk) == "spk:vivian"
    assert extract_voice_key(body_none) is None
    assert extract_voice_key(b"not-json") is None

    router = Router(
        [
            "http://127.0.0.1:8101",
            "http://127.0.0.1:8102",
            "http://127.0.0.1:8103",
            "http://127.0.0.1:8104",
        ],
        affinity_slack=1,
    )
    home = router.home_worker(key_a)
    w1 = router.pick(key_a)
    assert w1 is home
    home.in_flight += 1
    w2 = router.pick(key_a)
    assert w2 is home
    home.in_flight += 1
    w3 = router.pick(key_a)
    assert w3 is not home
    assert w3.in_flight == 0
    assert router.affinity_hits == 2
    assert router.affinity_overflows == 1

    for w in router.workers:
        w.in_flight = 0
    picks = [router.pick(None).name for _ in range(4)]
    assert len(set(picks)) == 4


def test_runner_slot_kv_prefix_allocation_and_disable_cache() -> None:
    from types import SimpleNamespace

    from furiosa_opt_vllm.omni import talker

    runner = object.__new__(talker.Runner)
    runner._use_fast_talker = True
    runner._free_slots = [0, 1, 2]
    runner._slot_prefixes = {0: (("voice-a",), 24)}
    runner.speaker = SimpleNamespace(fast_decode=lambda *a: None)  # type: ignore[assignment]
    runner.prompts = SimpleNamespace(_disable_voice_cache=False)  # type: ignore[assignment]

    slot, hit = runner._alloc_slot(("voice-a",))
    assert (slot, hit) == (0, True)
    runner._free_slots.append(0)

    slot, hit = runner._alloc_slot(("voice-b",))
    assert (slot, hit) == (1, False)
    runner._slot_prefixes[1] = (("voice-b",), 30)
    runner._free_slots.append(1)

    slot, hit = runner._alloc_slot(("voice-c",))
    assert (slot, hit) == (2, False)
    runner._slot_prefixes[2] = (("voice-c",), 28)
    runner._free_slots.append(2)

    slot, hit = runner._alloc_slot(("voice-d",))
    assert (slot, hit) == (0, False)
    assert 0 not in runner._slot_prefixes
    runner._free_slots.append(0)

    runner.prompts._disable_voice_cache = True
    slot, hit = runner._alloc_slot(("voice-b",))
    assert hit is False


def test_pe4_tput_yaml_uses_fast_first_chunk() -> None:
    from pathlib import Path

    import yaml

    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "furiosa_opt_vllm"
        / "omni"
        / "qwen3_tts_pe4_tput.yaml"
    )
    cfg = yaml.safe_load(cfg_path.read_text())
    extra = cfg["stages"][0]["additional_config"]
    assert extra["codec_chunk_ramp"] == [1, 25]
    assert extra["busy_chunk_ramp"] == [1, 25]
    assert extra["rescue_margin_s"] == 0.0


def test_rescue_margin_can_be_disabled_for_tput_mode() -> None:
    from furiosa_opt_vllm.omni import talker

    runner = object.__new__(talker.Runner)
    runner.rescue_margin_s = 0.0
    assert runner._should_rescue(is_done=False, n_pending=1, target=25, raw_margin_s=0.05) is False

    runner.rescue_margin_s = 0.12
    assert runner._should_rescue(is_done=False, n_pending=1, target=25, raw_margin_s=0.05) is True
    assert runner._should_rescue(is_done=False, n_pending=1, target=25, raw_margin_s=0.20) is False


def test_router_never_crosses_wave_boundary_for_affinity() -> None:
    from furiosa_opt_vllm.omni.router import Router

    router = Router(
        [
            "http://127.0.0.1:8101",
            "http://127.0.0.1:8102",
            "http://127.0.0.1:8103",
            "http://127.0.0.1:8104",
        ],
        affinity_slack=1,
    )
    key = "ref:deadbeef"
    home = router.home_worker(key)
    for boundary in (8, 16):
        for w in router.workers:
            w.in_flight = boundary
        other = next(w for w in router.workers if w is not home)
        other.in_flight = boundary - 1
        picked = router.pick(key)
        assert picked is other


def test_runner_alloc_slot_stays_within_active_wave() -> None:
    from types import SimpleNamespace

    from furiosa_opt_vllm.omni import talker

    runner = object.__new__(talker.Runner)
    runner._use_fast_talker = True
    runner.requests = {f"r{i}": None for i in range(7)}  # type: ignore[assignment]
    runner._free_slots = [0] + list(range(8, 32))
    runner._slot_prefixes = {0: (("voice-old",), 30), 20: (("voice-new",), 30)}
    runner.speaker = SimpleNamespace(fast_decode=lambda *a: None)  # type: ignore[assignment]
    runner.prompts = SimpleNamespace(_disable_voice_cache=False)  # type: ignore[assignment]

    slot, hit = runner._alloc_slot(("voice-new",))
    assert (slot, hit) == (0, False)


def test_streaming_dynamic_busy_ramp_and_urgency_clock_margin() -> None:
    from furiosa_opt_vllm.omni import talker

    runner = object.__new__(talker.Runner)
    runner.chunk_ramp = (2, 4, 8, 16, 28)
    runner.busy_chunk_ramp = (4, 10, 28)
    runner.busy_streams = 4
    runner.requests = {f"r{i}": None for i in range(6)}  # type: ignore[assignment]

    st = talker.State(
        req_id="r0",
        blocks=[0],
        prompt=None,  # type: ignore[arg-type]
        texts=[],
        sampler=None,  # type: ignore[arg-type]
        effective_ramp=(2, 4, 8, 16, 28),
    )
    # Unemitted chunk_index == 0 switches dynamically onto busy_chunk_ramp under burst load.
    assert runner._chunk_target(st) == 4
    assert st.effective_ramp == (4, 10, 28)

    # codec_urgency subtracts 80 ms delivery+vocoder safety offset from client playback margin.
    st.emitted_frames = 4
    st.first_audio_at = 10.0
    tier, margin = st.codec_urgency(now=10.10, edf_margin_s=0.45)
    assert tier == 0
    assert abs(margin - 0.14) < 1e-6


def test_shared_voice_cache_roundtrip(tmp_path, monkeypatch) -> None:
    from collections import OrderedDict

    import torch

    from furiosa_opt_vllm.omni import talker

    monkeypatch.setattr(talker, "upload", lambda _dev, t: t.clone())

    def make_p(disable: bool):
        p = object.__new__(talker.Prompts)
        p.device = None  # type: ignore[assignment]
        p.voices = OrderedDict()
        p.references = OrderedDict()
        p._disable_voice_cache = disable
        p._shared_voice_dir = None if disable else tmp_path
        p._max_voices = 8
        p._ref_codec_sums = OrderedDict()
        p._voice_prefixes = OrderedDict()
        p._raw_clips = OrderedDict()
        return p

    w1 = make_p(disable=False)
    w2 = make_p(disable=False)
    w_off = make_p(disable=True)

    codes = [[i + g for g in range(talker.GROUPS)] for i in range(4)]
    emb = torch.linspace(-1.0, 1.0, 2048, dtype=torch.bfloat16).reshape(1, 2048)
    w1._store_shared_voice("voice-x", codes=codes, emb=emb)

    info = {
        "ref_audio": [[0.0]],
        talker.REF_AUDIO_CACHE_KEY: ["voice-x"],
    }
    assert w2._encode_request(info) is None
    assert w2.references["voice-x"] == codes
    assert torch.equal(w2.voices["voice-x"], emb)

    spec_off = w_off._encode_request(info)
    assert spec_off is not None and spec_off[2] is True and spec_off[3] is True


def test_fast_step_pe4_wiring_and_fallback() -> None:
    from types import SimpleNamespace

    import numpy as np
    import torch

    from furiosa_opt_vllm.omni import talker

    calls: list[tuple[str, object]] = []

    class FakeSpeaker:
        rows = 16
        max_slots = 32

        def fast_decode(self, slots, positions, rows_list):
            calls.append(("fast_decode", (list(slots), list(positions), len(rows_list))))
            return np.zeros((len(slots), talker.ROWS), dtype=np.float32)

        def fast_mixed_step(self, fast_items, slots, positions, rows_list):
            calls.append(("fast_mixed_step", (len(fast_items), list(slots))))
            return np.zeros((len(slots), talker.ROWS), dtype=np.float32)

        def fast_step_pe4(
            self,
            prefill_items,
            decode_slots,
            decode_positions,
            override_rows,
            next_texts,
            reset_seen_slots,
            mask_eos,
            first_seeds,
            pred_seeds,
            **kwargs,
        ):
            calls.append(
                (
                    "fast_step_pe4",
                    (
                        len(prefill_items),
                        list(decode_slots),
                        [s for s, _ in override_rows],
                        list(reset_seen_slots),
                        list(mask_eos),
                    ),
                )
            )
            return [[10 + s] + [1] * 15 for s in decode_slots]

        def fast_frames(self, firsts, seeds, **kwargs):
            return np.array([[int(f)] + [2] * 15 for f in firsts], dtype=np.int32)

        def frame_rows(self, frames_in, texts):
            calls.append(("frame_rows", len(frames_in)))
            return torch.ones((len(frames_in), 4), dtype=torch.bfloat16)

        def sync_first_seen_pe4(self, slot_tokens):
            calls.append(("sync_first_seen_pe4", [(s, sorted(t)) for s, t in slot_tokens]))

    runner = object.__new__(talker.Runner)
    runner.speaker = FakeSpeaker()  # type: ignore[assignment]
    runner.cache = object()  # type: ignore[assignment]
    runner.fused_audio = False
    runner._has_connector = False
    runner._profile = False
    runner._last_exit = None
    runner._use_fast_talker = True
    runner._use_fast_step = True
    runner._free_slots = list(range(2, 32))
    runner._slot_prefixes = {}
    runner._staged_fast_slots = set()
    runner.subtalker = dict(talker.SUBTALKER)
    runner.prompts = SimpleNamespace(
        eos=2150,
        pad=torch.zeros((1, 4), dtype=torch.bfloat16),
        submit_encode_batch=lambda infos: None,
        finish_encode_batch=lambda plan: {},
    )  # type: ignore[assignment]

    def make_state(rid: str, slot: int, top_p: float = 1.0) -> talker.State:
        sp = SimpleNamespace(
            temperature=0.9, top_k=50, top_p=top_p, repetition_penalty=1.05, min_tokens=2, seed=42
        )
        return talker.State(
            req_id=rid,
            blocks=[0],
            prompt=torch.zeros((3, 4), dtype=torch.bfloat16),
            texts=[torch.full((1, 4), float(i), dtype=torch.bfloat16) for i in range(4)],
            sampler=talker.Sampler.of(sp, 2150),
            computed=2,
            slot=slot,
            prompt_len=3,
        )

    runner.requests = {"r0": make_state("r0", 0), "r1": make_state("r1", 1)}

    def sched(num_tokens: dict[str, int]):
        return SimpleNamespace(
            scheduled_new_reqs=[],
            finished_req_ids=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
            num_scheduled_tokens=num_tokens,
        )

    # Step 0: both slots finish prompt -> override_rows=[0,1], reset_seen=[0,1], mask_eos=[T,T]
    runner.execute_model(sched({"r0": 1, "r1": 1}))
    assert calls[-1] == ("fast_step_pe4", (0, [0, 1], [0, 1], [0, 1], [True, True]))

    # Step 1: only r0 scheduled -> r0 skips override_rows & reset_seen; r1 becomes unstaged
    runner.execute_model(sched({"r0": 1}))
    assert calls[-1] == ("fast_step_pe4", (0, [0], [], [], [True]))

    # Step 2: r0+r1 scheduled -> r0 skips override; r1 lazily rebuilds next via frame_rows
    runner.execute_model(sched({"r0": 1, "r1": 1}))
    assert ("frame_rows", 1) in calls[-2:]
    assert calls[-1] == ("fast_step_pe4", (0, [0, 1], [1], [], [False, True]))

    # Step 3: r1 switches to top_p=0.9 -> falls back to fast_decode + sync_first_seen_pe4
    runner.requests["r1"].sampler.top_p = 0.9
    calls.clear()
    runner.execute_model(sched({"r0": 1, "r1": 1}))
    names = [c[0] for c in calls]
    assert (
        "fast_decode" in names and "sync_first_seen_pe4" in names and "fast_step_pe4" not in names
    )
    assert runner.requests["r0"].seen_on_device_valid and runner.requests["r1"].seen_on_device_valid
