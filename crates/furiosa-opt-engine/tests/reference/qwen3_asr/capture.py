#!/usr/bin/env python3
"""Capture Qwen3-ASR Rust device-test references from pinned Hugging Face assets."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

ROOT = Path(__file__).resolve().parents[5]
INVENTORY = json.loads((ROOT / "docs/models/inventory.json").read_text())


def test_checkpoint(repository: str) -> dict[str, Any]:
    return next(entry for entry in INVENTORY["test_checkpoints"] if entry["id"] == repository)


MODEL = test_checkpoint("Qwen/Qwen3-ASR-1.7B-hf")
AUDIO = test_checkpoint("bezzam/audio_samples")
REPOSITORY = MODEL["id"]
REVISION = MODEL["revision"]
AUDIO_REPOSITORY = AUDIO["id"]
AUDIO_REVISION = AUDIO["revision"]
AUDIO_FILE = AUDIO["download"][0]
AUDIO_SHA256 = AUDIO["sha256"]
EXPECTED_TRANSCRIPT = AUDIO["expected_text"]
SAMPLE_RATE = 16_000
LAUNCH_FRAMES = 800
FRAME_CHUNK = 100


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    save_file(
        {name: value.detach().contiguous().cpu() for name, value in tensors.items()},
        str(path),
    )


def frontend_rows(tower: Any, features: torch.Tensor) -> torch.Tensor:
    """Reproduce the engine's padded 8-second convolutional frontend in PyTorch."""
    if features.ndim != 3 or features.shape[0] != 1 or features.shape[1] != 128:
        raise ValueError(f"expected [1, 128, frames] features, got {tuple(features.shape)}")
    frames = features.shape[-1]
    if frames > LAUNCH_FRAMES:
        raise ValueError(f"reference clip uses {frames} mel frames; launch holds {LAUNCH_FRAMES}")
    padded = F.pad(features, (0, LAUNCH_FRAMES - frames))
    chunks = padded.view(1, 128, 8, FRAME_CHUNK).permute(0, 2, 1, 3).reshape(8, 1, 128, FRAME_CHUNK)
    encoded = F.gelu(tower.conv2d1(chunks))
    encoded = F.gelu(tower.conv2d2(encoded))
    encoded = F.gelu(tower.conv2d3(encoded))
    batch, channels, frequencies, times = encoded.shape
    encoded = tower.conv_out(
        encoded.permute(0, 3, 1, 2).contiguous().view(batch, times, channels * frequencies)
    )
    positions = tower.positional_embedding.positional_embedding[:times].to(encoded.dtype)
    live = (encoded + positions).reshape(8 * times, -1)
    if live.shape[0] != 104:
        raise ValueError(f"expected 104 encoded rows for an 8-second launch, got {live.shape[0]}")
    # The remaining 24 rows have zero convolution output and the repeated positional embedding.
    tail = positions[torch.arange(24) % times]
    return torch.cat((live, tail), dim=0)


def capture(cache_dir: Path, output: Path) -> None:
    audio = Path(
        hf_hub_download(
            repo_id=AUDIO_REPOSITORY,
            filename=AUDIO_FILE,
            revision=AUDIO_REVISION,
            repo_type="dataset",
            cache_dir=cache_dir,
        )
    )
    if sha256(audio) != AUDIO_SHA256:
        raise RuntimeError(f"pinned audio SHA-256 mismatch: {audio}")

    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(0)

    processor = AutoProcessor.from_pretrained(
        REPOSITORY,
        revision=REVISION,
        cache_dir=cache_dir,
        local_files_only=True,
    )
    model = (
        Qwen3ASRForConditionalGeneration.from_pretrained(
            REPOSITORY,
            revision=REVISION,
            cache_dir=cache_dir,
            local_files_only=True,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        .cpu()
        .eval()
    )

    # Preserve the clip's valid mel length; the model pads only to a 100-frame encoder window.
    inputs = processor.apply_transcription_request(
        str(audio),
        return_tensors="pt",
        padding="longest",
        sampling_rate=SAMPLE_RATE,
    )
    input_features = inputs["input_features"].cpu().float()
    valid_frames = int(inputs["input_features_mask"][0].sum())
    if valid_frames <= 0 or valid_frames > LAUNCH_FRAMES:
        raise ValueError(f"reference audio has {valid_frames} valid mel frames")
    valid_features = input_features[..., :valid_frames]
    prompt = inputs["input_ids"].cpu().to(torch.int32)

    with torch.inference_mode():
        encoded = model.model.get_audio_features(
            input_features=inputs["input_features"],
            input_features_mask=inputs["input_features_mask"],
        ).pooler_output
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=128)
    continuation = generated[:, prompt.shape[1] :].cpu().to(torch.int32)
    audio_rows = encoded.cpu().to(torch.bfloat16)
    embedded_f32 = frontend_rows(model.model.audio_tower, valid_features).float()
    # Capture the BF16 computation, including rounded weights, inputs and intermediate rows.
    # Casting the FP32 result alone cannot calibrate the device's BF16 accumulation error.
    model.model.audio_tower.to(dtype=torch.bfloat16)
    embedded = frontend_rows(model.model.audio_tower, valid_features.to(torch.bfloat16))

    output.mkdir(parents=True, exist_ok=True)
    save(
        output / "inputs.safetensors",
        {
            "prompt": prompt,
            "input_features": valid_features[0].contiguous(),
        },
    )
    save(
        output / "outputs.safetensors",
        {
            "continuation": continuation[0].contiguous(),
            "audio_rows": audio_rows.contiguous(),
        },
    )
    save(output / "encoder.safetensors", {"embedded": embedded, "embedded_f32": embedded_f32})
    (output / "capture.py").write_bytes(Path(__file__).read_bytes())
    (output / "freeze.txt").write_text(
        "\n".join(
            sorted(
                f"{dist.metadata['Name']}=={dist.version}"
                for dist in importlib.metadata.distributions()
            )
        )
        + "\n",
        encoding="utf-8",
    )
    files = [
        "inputs.safetensors",
        "outputs.safetensors",
        "encoder.safetensors",
        "capture.py",
        "freeze.txt",
    ]
    manifest = {
        "model": {"repository": REPOSITORY, "revision": REVISION},
        "audio": {
            "repository": AUDIO_REPOSITORY,
            "revision": AUDIO_REVISION,
            "file": AUDIO_FILE,
            "sha256": AUDIO_SHA256,
            "valid_mel_frames": valid_frames,
            "transcript": processor.decode(continuation.to(torch.long))[0],
            "expected_text": EXPECTED_TRANSCRIPT,
        },
        "settings": {
            "torch_dtype": "float32",
            "seed": 0,
            "threads": 1,
            "generation": {"do_sample": False, "max_new_tokens": 128},
        },
        "files": {name: sha256(output / name) for name in files},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir", type=Path, required=True, help="HF Hub cache containing the pinned model"
    )
    parser.add_argument("--output", type=Path, required=True, help="reference bundle directory")
    args = parser.parse_args()
    capture(args.cache_dir, args.output)


if __name__ == "__main__":
    main()
