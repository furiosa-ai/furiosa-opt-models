"""The private capture of one upstream generation, checked before a test reads it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from tests.integrations.inventory import INVENTORY

MODEL = "MiniMaxAI/MiniMax-H3"
REVISION = INVENTORY.revisions[MODEL]
CHECKPOINT = f"{MODEL}@{REVISION} (FL2VA/)"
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


def tensor(value: object, shape: tuple[int, ...], dtype: torch.dtype, name: str) -> torch.Tensor:
    """Report contracts without putting private tensor values in assertion output."""
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != dtype:
        pytest.fail(f"{name}: unexpected tensor shape or dtype", pytrace=False)
    if not bool(torch.isfinite(value).all()):
        pytest.fail(f"{name}: nonfinite tensor", pytrace=False)
    return value


def read_reference(reference: Path) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    try:
        manifest = json.loads((reference / "manifest.json").read_text())
        if not isinstance(manifest, dict) or not isinstance(manifest.get("workload"), dict):
            raise ValueError("expected a reference manifest")
        if manifest["checkpoint"] != CHECKPOINT:
            pytest.fail(
                "reference checkpoint identity differs from the selected FL2VA revision",
                pytrace=False,
            )
        workload = manifest["workload"]
        if any(workload.get(key) != value for key, value in REFERENCE_WORKLOAD.items()):
            pytest.fail("reference workload differs from the recorded request", pytrace=False)
        for name, expected in REFERENCE_HASHES.items():
            with (reference / name).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected or manifest["sha256"][name] != expected:
                pytest.fail(f"reference differs from the pinned capture: {name}", pytrace=False)
        inputs = load_file(reference / "inputs.safetensors")
        outputs = load_file(reference / "outputs.safetensors")
    except (OSError, ValueError, KeyError, TypeError, SafetensorError):
        pytest.fail(
            "reference requires a valid manifest and its two hashed tensor files",
            pytrace=False,
        )
    if set(inputs) != {"text_embeddings", "text_tags"} or set(outputs) != {"frames", "waveform"}:
        pytest.fail("reference has unexpected input/output tensor names", pytrace=False)
    _ = tensor(inputs["text_embeddings"], (77, 5120), torch.bfloat16, "text embeddings")
    _ = tensor(inputs["text_tags"], (77,), torch.int64, "text tags")
    _ = tensor(outputs["frames"], (5, 768, 1344, 3), torch.uint8, "reference frames")
    _ = tensor(outputs["waveform"], (1, 2, 165600), torch.float32, "reference waveform")
    return inputs, outputs
