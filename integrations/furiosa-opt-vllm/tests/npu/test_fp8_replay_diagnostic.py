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
from integrations.conftest import INVENTORY, Device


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


def _channel_full_prefill(directory: str, tokens: list[int]) -> tuple[Any, dict[str, Any]]:
    """Run the channel test's restored-weight oracle in one 33-token HF call."""
    import numpy as np
    import torch
    from integrations.reference import Reference
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        for layer in model.model.layers:
            for module in layer.modules():
                if isinstance(module, torch.nn.Linear):
                    weight = module.weight
                    magnitude = weight.float().abs().amax(dim=1, keepdim=True)
                    weight.copy_(Reference.fp8_weight(weight, magnitude))
    Reference.qwen3_norms(model)
    with torch.inference_mode():
        result = model(
            input_ids=torch.tensor([tokens]),
            use_cache=True,
            logits_to_keep=0,
        )
    logits = result.logits[0].float().cpu().numpy().copy()
    layers = {}
    for number, layer in enumerate(result.past_key_values.layers):
        key = layer.keys[0].transpose(0, 1).float().cpu().numpy()
        value = layer.values[0].transpose(0, 1).float().cpu().numpy()
        layers[f"layer_{number:02d}"] = np.stack((key, value), axis=1)
    return logits, layers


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
    # The engine and HF reference load config and weights. Offline Pod caches need not contain
    # unrelated repository files such as LICENSE or README for this opt-in replay.
    directory = snapshot_download(
        checkpoint, revision=revision, allow_patterns=["*.json", "*.safetensors"]
    )

    device = engine.Device(engine.Placement([chip], range(8)))
    decoder = weights = cache = logits = ids = request = None
    layer = visible = None
    try:
        source = engine.Checkpoint(directory)
        decoder = engine.Decoder(
            source, batch_invariant=fixed, quantization=quantization
        )
        assert isinstance(decoder, engine.Decoder)
        weights = decoder.load(source, device)
        block = decoder.cache.pools[0].block
        blocks = list(range((len(context) + block - 1) // block))
        cache = engine.decoder.Cache(decoder.cache, device, len(blocks))
        consumed = 0
        # Reproduce the channel test's single 33-row adaptive call. Fixed tiling
        # admits 16 rows on online 0.6B/4B, so split only those prefixes.
        if not fixed:
            assert len(prompt) <= decoder.rows
        for start in range(0, len(prompt), decoder.rows):
            part = prompt[start : start + decoder.rows]
            ids = engine.HostTensor(part, dtype="int32").to_hbm(device)
            request = engine.decoder.Request([blocks], consumed, ids, engine.decoder.Keep.ALL)
            logits = decoder.logits(weights, cache, [request])
            consumed += len(part)
        for token in generated[:target]:
            ids = engine.HostTensor([token], dtype="int32").to_hbm(device)
            request = engine.decoder.Request([blocks], consumed, ids, engine.decoder.Keep.ALL)
            logits = decoder.logits(weights, cache, [request])
            consumed += 1
        assert consumed == len(context) and logits is not None
        selected = -1 if fixed else target
        host_logits = logits.to_host().numpy().copy()
        actual_logits = host_logits[selected]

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
        # Release every device alias before the fixture lease can be released on failure.
        del visible, layer, logits, request, ids, cache, weights, decoder, device

    with np.load(artifact, allow_pickle=False) as saved:
        saved_actual = saved["actual"][target, : metadata["expected_shape"][1]]
        saved_expected = saved["expected"][target]
        channel_saved_actual = saved["actual"].copy() if not fixed else None
        channel_saved_expected = saved["expected"].copy() if not fixed else None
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
    channel_replay_row_tv = None
    if not fixed:
        assert channel_saved_actual is not None
        replayed_rows = host_logits[:, : channel_saved_actual.shape[1]]
        assert replayed_rows.shape == channel_saved_actual.shape
        channel_replay_row_tv = [
            float(np.abs(_probabilities(actual) - _probabilities(saved)).sum() / 2)
            for actual, saved in zip(replayed_rows, channel_saved_actual, strict=True)
        ]
        channel_replay_raw_max = float(np.abs(replayed_rows - channel_saved_actual).max())
        reproduced = reproduced and max(channel_replay_row_tv) <= 0.001
        reproduced = reproduced and channel_replay_raw_max <= 0.001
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
    if channel_replay_row_tv is not None:
        summary["channel_replay_vs_saved_row_tv"] = channel_replay_row_tv
        summary["channel_replay_vs_saved_raw_max_abs"] = channel_replay_raw_max
    # Online expected K/V sidecars used the pre-3a0 FP32-scale oracle. Comparing
    # them with the corrected BF16-scale contract would misidentify divergence.
    # The channel saved K/V sidecar came from 33 one-token HF calls. Only the
    # block sidecar shares this replay's prefill execution mode.
    reference = _expected_kv(artifact.parent, label, context) if quantization is None else None
    summary["kv_comparison_interpretable"] = False
    if label.startswith("online-fp8:"):
        summary["kv_comparison_status"] = "suppressed: saved online oracle predates BF16 correction"
    elif not fixed:
        summary["kv_comparison_status"] = "suppressed: saved channel KV used tokenwise HF calls"
    elif reproduced:
        summary["kv_comparison_status"] = "reproduced replay"
    else:
        summary["kv_comparison_status"] = "replay drifted from saved actual logits"
    if reference is None and not label.startswith("online-fp8:"):
        if fixed:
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
    if not fixed:
        assert channel_saved_actual is not None and channel_saved_expected is not None
        full_logits, full_kv = _channel_full_prefill(directory, prompt)
        actual_rows = host_logits[:, : full_logits.shape[1]]
        assert actual_rows.shape == full_logits.shape == channel_saved_expected.shape
        row_tv = [
            float(np.abs(_probabilities(actual) - _probabilities(expected)).sum() / 2)
            for actual, expected in zip(actual_rows, full_logits, strict=True)
        ]
        centered = (actual_rows - actual_rows.mean(axis=1, keepdims=True)) - (
            full_logits - full_logits.mean(axis=1, keepdims=True)
        )
        row_centered_max_abs = np.abs(centered).max(axis=1).tolist()
        tokenwise_vs_full_tv = [
            float(np.abs(_probabilities(saved) - _probabilities(full)).sum() / 2)
            for saved, full in zip(channel_saved_expected, full_logits, strict=True)
        ]
        full_kv_difference = {}
        assert full_kv.keys() == layers.keys()
        for name, actual in layers.items():
            expected = full_kv[name]
            assert actual.shape == expected.shape == (len(prompt), 2, heads, width)
            delta = actual - expected
            full_kv_difference[name] = {
                "max_abs": float(np.abs(delta).max()),
                "rms": float(np.sqrt(np.mean(delta * delta))),
                "row_rms": np.sqrt(np.mean(delta * delta, axis=(1, 2, 3))).tolist(),
            }
        summary["channel_full_prefill"] = {
            "snapshot_commit": Path(directory).name,
            "execution_mode": "one 33-token HF prefill, matching the engine call",
            "engine_vs_full_prefill_row_tv": row_tv,
            "engine_vs_full_prefill_row_centered_max_abs": row_centered_max_abs,
            "saved_tokenwise_vs_full_prefill_row_tv": tokenwise_vs_full_tv,
            "kv_difference": full_kv_difference,
            "saved_capture_revision_known": False,
        }
        # Both sides above used this run's resolved snapshot and one full prefill.
        # The older saved-artifact reproduction gate is an independent result.
        summary["channel_full_prefill_comparison_interpretable"] = True
        np.savez_compressed(
            output / "channel-full-prefill-logits.npz",
            engine=actual_rows,
            reference=full_logits,
            saved_actual=channel_saved_actual,
            saved_tokenwise=channel_saved_expected,
        )
        np.savez_compressed(output / "channel-full-prefill-kv.npz", **full_kv)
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
    # Hold the fixture lease until each replay has dropped all device aliases.
    with Device.open(1) as lease:
        for index, artifact in enumerate(artifacts):
            _replay(artifact, root / "output" / f"case-{index}", lease.chips[0])
