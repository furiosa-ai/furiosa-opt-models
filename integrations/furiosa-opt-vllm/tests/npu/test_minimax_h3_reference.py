"""Opt-in H3 whole-request external-reference contract.

Run this module with --checkpoint PATH (local FL2VA directory or repository root),
--references (the parent of the private reference tag directory, defaulting to the XDG cache), and
four leased RNGD chips. The raw reference uses the migrated whole-request generation adapter.
Both serving adapters use the shared Pipeline; this module checks its recorded video/audio output.
All inputs are local and comparisons stay in memory.
"""

from __future__ import annotations

import gc
import hashlib
import json
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias
from unittest.mock import patch

import pytest
import torch
from integrations.conftest import Device, Inventory
from integrations.h3 import JIT_SCRIPT_DEPRECATION
from integrations.h3 import checkpoint as resolve_checkpoint

if TYPE_CHECKING:
    from vllm_omni.diffusion.worker.utils import StepRequestState

    from furiosa_opt_vllm.omni.minimax_h3.pipeline import H3Pipeline

pytestmark = [
    pytest.mark.local_checkpoint,
    pytest.mark.model(name="MiniMaxAI/MiniMax-H3"),
    pytest.mark.filterwarnings(JIT_SCRIPT_DEPRECATION),
]

REVISION = Inventory.load().revisions["MiniMaxAI/MiniMax-H3"]
CHECKPOINT = f"MiniMaxAI/MiniMax-H3@{REVISION} (FL2VA/)"
REFERENCE_TAG = f"MiniMaxAI--MiniMax-H3@{REVISION[:7]}"
REFERENCE_HASHES = {
    "inputs.safetensors": "ddefe6201e29e3e6a23bbaa214d125573f68efd21eadb6a65a4f355e86cc8ca3",
    "outputs.safetensors": "a8d488c1b5874eb69e9565281805b86b69f804224a156647f6d49acf68c04fae",
}
REFERENCE_WORKLOAD = {
    "task": "t2va",
    "seed": 424242424251,
    "steps": 50,
    "width": 1344,
    "height": 768,
    "frames": 124,
    "fps": 24,
    "flow_shift": 12,
    "audio_flow_shift": 3,
    "sampler": "euler",
}
CAPTURED = [0, 31, 62, 93, 123]
# Raw-output bounds account for the reference run's sensitivity to BF16 rounding of initial noise.
FRAMES, WAVEFORM = (0.975045, 0.2231), (0.970748, 0.2419)
Statistics: TypeAlias = tuple[float, float] | None


@dataclass(repr=False)
class H3Reference:
    checkpoint: Path
    inputs: dict[str, torch.Tensor]
    outputs: dict[str, torch.Tensor]


@dataclass(repr=False)
class Loaded:
    model: H3Pipeline


def tensor(value: object, shape: tuple[int, ...], dtype: torch.dtype, name: str) -> torch.Tensor:
    """Report contracts without putting private tensor values in assertion output."""
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != dtype:
        pytest.fail(f"{name}: unexpected tensor shape or dtype", pytrace=False)
    if not bool(torch.isfinite(value).all()):
        pytest.fail(f"{name}: nonfinite tensor", pytrace=False)
    return value


@pytest.fixture(scope="module")
def reference_tag() -> str:
    """Use the private capture's fixed tag independently of the public inventory."""
    return REFERENCE_TAG


@pytest.fixture(scope="module")
def h3_reference(reference: Path, local_checkpoint: Path) -> H3Reference:
    checkpoint = local_checkpoint
    if not (checkpoint / "model_index.json").is_file():
        checkpoint /= "FL2VA"
    if not checkpoint.is_dir():
        pytest.fail(f"FL2VA checkpoint directory missing at {checkpoint}", pytrace=False)
    # Check an available Hub snapshot identity; copied local directories still undergo the
    # engine's full component-schema and strict weight validation when loaded below.
    for parent in (checkpoint, *checkpoint.parents):
        if parent.parent.name == "snapshots" and parent.name != REVISION:
            pytest.fail("local H3 snapshot revision differs from the reference", pytrace=False)
    inputs, outputs = read_reference(reference)
    return H3Reference(checkpoint, inputs, outputs)


def read_reference(reference: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    try:
        manifest = json.loads((reference / "manifest.json").read_text())
        if not isinstance(manifest, dict) or not isinstance(manifest.get("workload"), dict):
            raise ValueError("expected an H3 reference manifest")
        if manifest["checkpoint"] != CHECKPOINT:
            pytest.fail(
                "H3 reference checkpoint identity differs from the selected FL2VA revision",
                pytrace=False,
            )
        workload = manifest["workload"]
        if any(workload.get(key) != value for key, value in REFERENCE_WORKLOAD.items()):
            pytest.fail("H3 reference workload differs from the recorded request", pytrace=False)
        for name, expected in REFERENCE_HASHES.items():
            with (reference / name).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected or manifest["sha256"][name] != expected:
                pytest.fail(f"H3 reference differs from the pinned capture: {name}", pytrace=False)
        inputs = load_file(reference / "inputs.safetensors")
        outputs = load_file(reference / "outputs.safetensors")
    except (OSError, ValueError, KeyError, TypeError, SafetensorError):
        pytest.fail(
            "H3 reference requires a valid manifest and its two hashed tensor files",
            pytrace=False,
        )
    if set(inputs) != {"text_embeddings", "text_tags"} or set(outputs) != {"frames", "waveform"}:
        pytest.fail("H3 reference has unexpected input/output tensor names", pytrace=False)
    _ = tensor(inputs["text_embeddings"], (77, 5120), torch.bfloat16, "text embeddings")
    _ = tensor(inputs["text_tags"], (77,), torch.int64, "text tags")
    _ = tensor(outputs["frames"], (5, 768, 1344, 3), torch.uint8, "reference frames")
    _ = tensor(outputs["waveform"], (1, 2, 165600), torch.float32, "reference waveform")
    return inputs, outputs


def test_rejects_replaced_reference_with_matching_manifest(tmp_path: Path) -> None:
    name = "inputs.safetensors"
    untrusted = b"replacement input"
    _ = (tmp_path / name).write_bytes(untrusted)
    _ = (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "checkpoint": CHECKPOINT,
                "workload": REFERENCE_WORKLOAD,
                "sha256": {name: hashlib.sha256(untrusted).hexdigest()},
            }
        )
    )
    with pytest.raises(pytest.fail.Exception, match=f"differs from the pinned capture: {name}"):
        _ = read_reference(tmp_path)


@pytest.fixture(scope="module")
def h3_distributed(
    local_checkpoint: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    import huggingface_hub.constants
    import vllm.platforms
    import vllm_omni.platforms
    from vllm.platforms.cpu import CpuPlatform
    from vllm.utils import mem_utils
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    from furiosa_opt_vllm.omni.platform import Platform

    _ = resolve_checkpoint(local_checkpoint)  # Validate local inputs before model/device setup.
    rendezvous = tmp_path_factory.mktemp("h3-distributed") / "rendezvous"
    with ExitStack() as stack:
        environment = stack.enter_context(pytest.MonkeyPatch.context())
        device = stack.enter_context(Device.open(4))
        stack.enter_context(device.bind())
        stack.enter_context(patch.object(vllm.platforms, "_current_platform", CpuPlatform()))
        stack.enter_context(patch.object(vllm_omni.platforms, "_current_omni_platform", Platform()))
        stack.enter_context(patch.object(mem_utils, "current_platform", Platform()))
        environment.setenv("HF_HUB_OFFLINE", "1")
        environment.setenv("TRANSFORMERS_OFFLINE", "1")
        environment.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
        try:
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                backend="gloo",
                distributed_init_method=rendezvous.as_uri(),
            )
            initialize_model_parallel(
                data_parallel_size=1, sequence_parallel_size=1, backend="gloo"
            )
            yield
        finally:
            # Runs after the loaded fixture's cached value is released, including framework
            # cycles that would otherwise retain native views and their chips.
            _ = gc.collect()
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.fixture(scope="module")
def h3_pipeline(local_checkpoint: Path, h3_distributed: None) -> Iterator[Loaded]:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.vllm_config import create_base_diffusion_vllm_config

    from furiosa_opt_vllm.omni.minimax_h3.pipeline import H3Pipeline
    from furiosa_opt_vllm.omni.pipeline import Runner

    del h3_distributed
    checkpoint = resolve_checkpoint(local_checkpoint)
    configuration = OmniDiffusionConfig(
        model=str(checkpoint),
        model_class_name="MiniMaxH3Pipeline",
        trust_remote_code=True,
        enforce_eager=True,
    )
    runner = Runner(
        create_base_diffusion_vllm_config(torch.device("cpu"), configuration),
        configuration,
        torch.device("cpu"),
    )
    # Runner opens the selected four-chip/all-eight-PE context before preparing host weights.
    runner.load_model()
    model = runner.pipeline
    if not isinstance(model, H3Pipeline):
        pytest.fail("Runner did not load the Rust H3 generation adapter", pytrace=False)
    loaded = Loaded(model)
    try:
        yield loaded
    finally:
        model.owner.device.synchronize()


def recorded(inputs: dict[str, torch.Tensor]) -> StepRequestState:
    """Use supplied conditioning with Omni scheduling and noise."""
    from vllm_omni.diffusion.worker.utils import StepRequestState
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning

    conditioning = MiniMaxH3EncoderConditioning(
        hidden_states=inputs["text_embeddings"],
        token_tags=inputs["text_tags"],
        task="t2va",
        height=768,
        width=1344,
        num_frames=124,
        latent_t=37,
        audio_t=207,
    )
    return StepRequestState(
        request_id="reference",
        sampling=OmniDiffusionSamplingParams(seed=424242424251, num_inference_steps=50, fps=24),
        prompt={"additional_information": {"encoder_output": conditioning.to_omni_payload()}},
    )


def compare(
    actual: torch.Tensor, expected: torch.Tensor, bounds: tuple[float, float], name: str
) -> None:
    actual, expected = actual.double().flatten(), expected.double().flatten()
    squared = (expected * expected).sum()
    cosine = float((actual * expected).sum() / ((actual * actual).sum() * squared).sqrt())
    relative = float((((actual - expected) ** 2).sum() / squared).sqrt())
    print(f"{name}: cosine={cosine:.9f}, relative L2={relative:.9f}", flush=True)
    if not (cosine >= bounds[0] and relative <= bounds[1]):
        pytest.fail(f"{name}: cosine={cosine:.9f}, relative L2={relative:.9f}", pytrace=False)


@pytest.mark.local_checkpoint
@pytest.mark.model(name="MiniMaxAI/MiniMax-H3")
def test_raw_reference(h3_pipeline: Loaded, h3_reference: H3Reference) -> None:
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

    request = recorded(h3_reference.inputs)
    batch = DiffusionRequestBatch(
        [
            OmniDiffusionRequest(
                prompt=request.prompt,
                sampling_params=request.sampling,
                request_id="reference",
            )
        ]
    )
    with torch.inference_mode():
        output = h3_pipeline.model.forward(batch).output
    if not isinstance(output, tuple) or len(output) != 2:
        pytest.fail("H3 raw request returned no video/audio pair", pytrace=False)
    video = tensor(output[0], (1, 124, 768, 1344, 3), torch.uint8, "generated video")
    waveform = tensor(output[1], (1, 2, 165600), torch.float32, "generated waveform")
    compare(video[0, CAPTURED], h3_reference.outputs["frames"], FRAMES, "video")
    compare(waveform, h3_reference.outputs["waveform"], WAVEFORM, "audio")
