"""Opt-in Llama FP8 head-score probe; no scratch checkpoint survives the test.

Create ``/workspace/.cache/furiosa-opt-models/pr-66-llama-fp8-head/enable`` to run it.
The pinned checkpoint's untied BF16 lm_head is replaced in a temporary shard by an
identity readout for hidden dimensions 0..4095. Its native FP8 body and token IDs are
unchanged. The diagnostic is ignored by the ordinary suite when the marker is absent.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from integrations.conftest import INVENTORY, Device
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import furiosa_opt_engine as engine

CHECKPOINT = "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic"
REVISION = "442e7f522277df12f53d63e8384087af31fbfc4b"
PROMPT = [
    128000,
    644,
    1257,
    25,
    16644,
    264,
    3566,
    2778,
    3319,
    11,
    17622,
    9959,
    47869,
    430,
    4320,
    279,
    3319,
    198,
    2929,
    25,
    3923,
    374,
    279,
    6864,
    315,
    5734,
    30,
]
FIRST_THREE = [720, 12465, 425]
TARGETS = [25, 220, 16]
HIDDEN = 4096
SAVED_BF16_SCORES = [16.75, 16.75, 15.3125]


def test_reconstructs_first_divergent_llama_fp8_head_scores() -> None:
    """Read the exact step-3 hidden row through an identity head, then restore three scores."""
    root = Path("/workspace/.cache/furiosa-opt-models/pr-66-llama-fp8-head")
    if not (root / "enable").is_file():
        pytest.skip("Llama FP8 head probe is explicitly disabled")
    assert INVENTORY.revisions[CHECKPOINT] == REVISION
    output = root / "output"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(
        snapshot_download(
            CHECKPOINT,
            revision=REVISION,
            allow_patterns=["*.json", "*.safetensors"],
        )
    )
    shards = list(checkpoint.glob("*.safetensors"))
    containing = []
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as source:
            if "lm_head.weight" in source.keys():
                containing.append(shard)
    assert len(containing) == 1
    head_shard = containing[0]

    with tempfile.TemporaryDirectory(prefix="llama-fp8-head-", dir=output) as temporary:
        fixture = Path(temporary)
        for path in checkpoint.iterdir():
            if path.is_file() and path.name != head_shard.name:
                (fixture / path.name).symlink_to(path)
        state = load_file(head_shard)
        head = state["lm_head.weight"]
        assert head.dtype == torch.bfloat16 and head.shape == (128256, HIDDEN)
        original = head[TARGETS].clone().float().numpy()
        head[:HIDDEN].copy_(torch.eye(HIDDEN, dtype=torch.bfloat16))
        save_file(state, fixture / head_shard.name, metadata={"format": "pt"})
        del state, head

        with Device.open(1) as lease:
            device = engine.Device(engine.Placement(lease.chips, range(8)))
            source = decoder = weights = cache = tokens = request = logits = None
            try:
                source = engine.Checkpoint(str(fixture))
                decoder = engine.Decoder(source)
                weights = decoder.load(source, device)
                block = decoder.cache.pools[0].block
                count = (len(PROMPT) + 8 + block - 1) // block
                blocks = list(range(count - 1, -1, -1))
                cache = engine.decoder.Cache(decoder.cache, device, count)
                consumed = 0
                for part in (PROMPT, *([token] for token in FIRST_THREE)):
                    tokens = engine.HostTensor(part, dtype="int32").to_hbm(device)
                    request = engine.decoder.Request(
                        [blocks], consumed, tokens, engine.decoder.Keep.LAST
                    )
                    logits = decoder.logits(weights, cache, [request])
                    consumed += len(part)
                assert consumed == len(PROMPT) + len(FIRST_THREE)
                assert logits is not None
                hidden = logits.to_host().numpy()[0, :HIDDEN].astype(np.float32).copy()
            finally:
                del logits, request, tokens, cache, weights, decoder, source, device

        scores64 = original.astype(np.float64) @ hidden.astype(np.float64)
        scores32 = original.astype(np.float32) @ hidden
        rounded = torch.tensor(scores64.astype(np.float32)).to(torch.bfloat16).float().numpy()
        assert np.isfinite(hidden).all() and np.isfinite(scores64).all()
        summary = {
            "checkpoint": CHECKPOINT,
            "revision": REVISION,
            "input_ids": [*PROMPT, *FIRST_THREE],
            "target_position": len(PROMPT) + len(FIRST_THREE) - 1,
            "cache_blocks": blocks,
            "readout": "temporary BF16 identity lm_head rows 0..4095; native FP8 body unchanged",
            "scores": [
                {
                    "token": token,
                    "cpu_fp64_dot": float(wide),
                    "cpu_fp32_dot": float(native),
                    "cpu_dot_rounded_to_bf16": float(transported),
                    "saved_engine_bf16": saved,
                }
                for token, wide, native, transported, saved in zip(
                    TARGETS, scores64, scores32, rounded, SAVED_BF16_SCORES, strict=True
                )
            ],
            "cpu_fp64_gap_220_minus_25": float(scores64[1] - scores64[0]),
            "cpu_candidate_top": TARGETS[int(np.argmax(scores64))],
            "cpu_rounded_bins_match_saved": bool(
                np.array_equal(rounded, np.asarray(SAVED_BF16_SCORES))
            ),
            "limitation": "CPU head accumulation, not the NPU pre-transport FP32 accumulator",
        }
        np.savez_compressed(output / "hidden.npz", input_ids=summary["input_ids"], hidden=hidden)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary))
