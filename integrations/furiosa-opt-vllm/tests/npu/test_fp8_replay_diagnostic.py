"""Replay captured FP8 failures on the engine and save their cache boundaries.

This diagnostic is opt-in. Put ``pr-66-fp8-replay/manifest.json`` under
``FURIOSA_OPT_REFERENCES`` (default ``/workspace/.cache/furiosa-opt-models``).
Its ``artifacts`` list names four NPZ files relative to that directory. Copy
their adjacent JSON files and block/channel KV sidecars there too. Results go
to ``pr-66-fp8-replay/output``. Compare ``replay_vs_saved_tv`` before
interpreting KV differences: a replay with different logits did not reproduce
the saved call.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from integrations.conftest import INVENTORY


def _probabilities(values: Any) -> Any:
    import numpy as np

    shifted = values.astype(np.float64) - np.max(values)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def _expected_kv(directory: Path, label: str, prefix: list[int]) -> Path | None:
    for metadata in directory.glob("kv-*.json"):
        record = json.loads(metadata.read_text())
        if (
            record.get("role") == "expected"
            and record.get("label") == label
            and record.get("input_ids", [])[: len(prefix)] == prefix
        ):
            candidate = metadata.with_suffix(".npz")
            if candidate.is_file():
                return candidate
    return None


def _replay(artifact: Path, output: Path, chip: int) -> None:
    import numpy as np
    from huggingface_hub import snapshot_download

    import furiosa_opt_engine as engine

    metadata = json.loads(artifact.with_suffix(".json").read_text())
    label = metadata["label"]
    prompt = [int(token) for token in metadata["input_ids"]]
    generated = [int(token) for token in metadata["generated_ids"]]
    target = int(np.argmax(metadata["row_variation"]))
    if label == "furiosa-ai/Qwen3-8B-FP8":
        checkpoint, quantization, fixed = label, None, True
    elif label == "channel-scaled:Qwen/Qwen3-0.6B":
        checkpoint, quantization, fixed = "Qwen/Qwen3-0.6B", "fp8_per_channel", False
    elif label in {
        "online-fp8:Qwen/Qwen3-0.6B",
        "online-fp8:Qwen/Qwen3-4B",
    }:
        checkpoint, quantization, fixed = label.removeprefix("online-fp8:"), "fp8_per_tensor", True
    else:
        raise ValueError(f"unsupported saved FP8 case: {label}")
    if fixed:
        assert target < len(generated)
    else:
        # The channel capture has a logit row for each prompt token.
        assert not generated and target < len(prompt)
    context = [*prompt, *generated[:target]] if fixed else prompt
    target_position = len(context) - 1 if fixed else target
    # The channel test used an unpinned snapshot, and its capture did not record
    # the resolved commit. Its current snapshot cannot prove checkpoint identity.
    revision = INVENTORY.revisions[checkpoint] if fixed else None
    directory = snapshot_download(checkpoint, revision=revision)

    device = engine.Device(engine.Placement([chip], range(8)))
    decoder = cache = logits = ids = request = None
    try:
        options = engine.LoadOptions()
        if fixed:
            options = options.batch_invariant()
        if quantization is not None:
            options = options.quantization(quantization)
        decoder = options.load(engine.Checkpoint(directory), device)
        assert isinstance(decoder, engine.Decoder)
        block = decoder.cache.pools[0].block
        blocks = list(range((len(context) + block - 1) // block))
        cache = engine.decoder.Cache(decoder.cache, len(blocks))
        consumed = 0
        # Reproduce the channel test's single 33-row adaptive call. Fixed tiling
        # admits 16 rows on online 0.6B/4B, so split only those prefixes.
        if not fixed:
            assert len(prompt) <= decoder.rows
        for start in range(0, len(prompt), decoder.rows):
            part = prompt[start : start + decoder.rows]
            ids = engine.HostTensor(part, dtype="int32").to_hbm(device)
            request = engine.decoder.Request([blocks], consumed, ids, engine.decoder.Keep.ALL)
            logits = decoder.logits([request], cache)
            consumed += len(part)
        for token in generated[:target]:
            ids = engine.HostTensor([token], dtype="int32").to_hbm(device)
            request = engine.decoder.Request([blocks], consumed, ids, engine.decoder.Keep.ALL)
            logits = decoder.logits([request], cache)
            consumed += 1
        assert consumed == len(context) and logits is not None
        selected = -1 if fixed else target
        actual_logits = logits.to_host().numpy()[selected].copy()

        # All four Qwen3 forms keep BF16 K/V in one pool, in position/KV/head/feature order.
        heads, width = 8, 128
        stride = 2 * heads * width * 2
        assert all(pool.bytes == pool.block * stride for pool in cache.spec.pools)
        layers = {}
        for number, layer in enumerate(cache.layers):
            visible = layer.slice(0, len(context) * stride)
            host = engine.HostBuffer(len(visible))
            visible.to_host(host).wait()
            words = np.frombuffer(host, dtype="<u2").copy()
            layers[f"layer_{number:02d}"] = (
                (words.astype(np.uint32) << 16)
                .view(np.float32)
                .reshape(len(context), 2, heads, width)
            )
    finally:
        # Release device aliases before releasing their owning cache and model.
        del logits, request, ids, cache, decoder, device

    with np.load(artifact, allow_pickle=False) as saved:
        saved_actual = saved["actual"][target, : metadata["expected_shape"][1]]
        saved_expected = saved["expected"][target]
    actual_logits = actual_logits[: len(saved_expected)]
    actual_prob = _probabilities(actual_logits)
    saved_prob = (
        np.exp(saved_actual)
        if metadata["actual_kind"] == "logprobs"
        else _probabilities(saved_actual)
    )
    expected_prob = _probabilities(saved_expected)
    replay_tv = float(np.abs(actual_prob - saved_prob).sum() / 2)
    replay_raw_max = (
        float(np.abs(actual_logits - saved_actual).max())
        if metadata["actual_kind"] == "logits"
        else None
    )
    # This is a reproduction gate, separate from the model test's 0.02 limit.
    # It prevents interpreting KV drift after a materially different replay.
    reproduced = replay_tv <= 0.001 and (replay_raw_max is None or replay_raw_max <= 0.001)
    summary: dict[str, Any] = {
        "label": label,
        "artifact": str(artifact),
        "checkpoint": checkpoint,
        "revision": revision,
        "loaded_snapshot_commit": Path(directory).name,
        "saved_revision_known": fixed,
        "target_step": target,
        "target_position": target_position,
        "prompt_ids": prompt,
        "consumed_ids": context,
        "quantization": quantization,
        "batch_invariant": fixed,
        "saved_expected_uses_prior_online_oracle": label.startswith("online-fp8:"),
        "replay_vs_saved_tv": replay_tv,
        "replay_vs_saved_raw_max_abs": replay_raw_max,
        "replay_reproduced": reproduced,
        "replay_vs_expected_tv": float(np.abs(actual_prob - expected_prob).sum() / 2),
        "saved_vs_expected_tv": float(np.abs(saved_prob - expected_prob).sum() / 2),
    }
    # Online expected K/V sidecars used the pre-3a0 FP32-scale oracle. Comparing
    # them with the corrected BF16-scale contract would misidentify divergence.
    reference = (
        None if label.startswith("online-fp8:") else _expected_kv(artifact.parent, label, context)
    )
    summary["kv_comparison_interpretable"] = False
    if label.startswith("online-fp8:"):
        summary["kv_comparison_status"] = "suppressed: saved online oracle predates BF16 correction"
    elif not fixed:
        summary["kv_comparison_status"] = "provisional: saved channel revision was not recorded"
    elif reproduced:
        summary["kv_comparison_status"] = "reproduced replay"
    else:
        summary["kv_comparison_status"] = "replay drifted from saved actual logits"
    if reference is None and not label.startswith("online-fp8:"):
        summary["kv_comparison_status"] = "saved expected KV sidecar is absent"
    if reference is not None:
        comparisons = {}
        with np.load(reference, allow_pickle=False) as expected:
            for name, actual in layers.items():
                values = expected[name][: target_position + 1]
                measured = actual[: target_position + 1]
                assert measured.shape == values.shape
                delta = measured.astype(np.float32) - values.astype(np.float32)
                comparisons[name] = {
                    "prefix_max_abs": float(np.abs(delta).max()),
                    "prefix_rms": float(np.sqrt(np.mean(delta * delta))),
                    "target_max_abs": float(np.abs(delta[-1]).max()),
                    "target_rms": float(np.sqrt(np.mean(delta[-1] * delta[-1]))),
                }
        summary["expected_kv"] = str(reference)
        summary["kv_difference"] = comparisons
        summary["kv_comparison_interpretable"] = reproduced and fixed
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "actual-kv.npz", input_ids=np.asarray(context, dtype=np.int64), **layers
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "label",
                    "replay_reproduced",
                    "replay_vs_saved_tv",
                    "replay_vs_expected_tv",
                )
            }
        )
    )


def test_replay_saved_fp8_prefixes() -> None:
    """Save targeted logits/KV only when the Pod scratch manifest is present."""
    references = Path(
        os.environ.get("FURIOSA_OPT_REFERENCES", "/workspace/.cache/furiosa-opt-models")
    )
    root = references / "pr-66-fp8-replay"
    manifest = root / "manifest.json"
    if not manifest.is_file():
        pytest.skip(f"no targeted FP8 replay manifest at {manifest}")
    names = json.loads(manifest.read_text())["artifacts"]
    assert len(names) == 4 and all(
        isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts
        for name in names
    )
    artifacts = [root / name for name in names]
    assert len(artifacts) == 4 and all(path.is_file() for path in artifacts)
    labels = {json.loads(path.with_suffix(".json").read_text())["label"] for path in artifacts}
    assert labels == {
        "furiosa-ai/Qwen3-8B-FP8",
        "channel-scaled:Qwen/Qwen3-0.6B",
        "online-fp8:Qwen/Qwen3-0.6B",
        "online-fp8:Qwen/Qwen3-4B",
    }
    chip = int(os.environ.get("FURIOSA_VISIBLE_CHIPS", "0").split(",")[0])
    for index, artifact in enumerate(artifacts):
        _replay(artifact, root / "output" / f"case-{index}", chip)
