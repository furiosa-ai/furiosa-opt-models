"""Replay captured FP8 failures on the engine and save their cache boundaries.

This diagnostic is opt-in. Set ``FURIOSA_OPT_LOGIT_DIAGNOSTICS`` and put
``pr-66-fp8-replay/manifest.json`` under ``FURIOSA_OPT_REFERENCES`` (default
``/workspace/.cache/furiosa-opt-models``). Its ``artifacts`` list names four
NPZ files relative to that directory; copy each adjacent JSON file too. Results
go to ``pr-66-fp8-replay/output``. The opt-in capture contains full-vocabulary
engine logits, reference scoring logits, and per-layer actual/reference K/V.
Compare ``replay_vs_saved_tv`` before interpreting K/V differences: a replay
with different logits did not reproduce the saved call.

The channel attention probe is a separate ignored diagnostic. Create
``pr-66-fp8-replay/enable-channel-attention-probe`` to enable its exact
33-token scratch-checkpoint replay. Its temporary checkpoint is deleted on
exit; matched engine/HF hidden rows go to ``output/channel-attention-residual-probe``.
The separate ``enable-channel-query-proxy`` sentinel enables an eight-head-at-a-time
query-weight-through-key-path check against a copied ``hf-layer0-*.npz`` sidecar.
``enable-channel-context-selector`` enables a scratch O selector for a bounded
inversion of the final-norm readout; small context differences remain unresolved.
``enable-online-0.6b-layer-zero`` enables a scratch readout of the exact saved
online 0.6B prefix after layer-zero attention, then after its MLP.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from integrations.conftest import INVENTORY, Device

CHANNEL_PREFIX_IDS = (
    785,
    3974,
    13876,
    38835,
    34208,
    916,
    279,
    15678,
    5562,
    13,
    576,
    3974,
    13876,
    38835,
    34208,
    916,
    279,
    15678,
    5562,
    13,
    576,
    3974,
    13876,
    38835,
    34208,
    916,
    279,
    15678,
    5562,
    13,
    576,
    3974,
    13876,
)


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


def _layer_differences(actual: dict[str, Any], expected: Any, rows: int) -> dict[str, Any]:
    """Summarize the earliest K/V boundary mismatch and preserve exact first coordinates."""
    import numpy as np

    differences: dict[str, Any] = {}
    earliest = None
    for name, measured_all in actual.items():
        measured = measured_all[:rows].astype(np.float32)
        values = expected[name][:rows].astype(np.float32)
        assert measured.shape == values.shape
        delta = measured - values
        first = np.argwhere(delta != 0)
        record = {
            "max_abs": float(np.abs(delta).max()),
            "rms": float(np.sqrt(np.mean(delta * delta))),
            "first_difference": None,
        }
        if len(first):
            index = tuple(int(value) for value in first[0])
            record["first_difference"] = {
                "position_keyvalue_head_dimension": list(index),
                "engine": float(measured[index]),
                "reference": float(values[index]),
                "delta": float(delta[index]),
            }
            if earliest is None:
                earliest = name
        differences[name] = record
    return {"earliest_divergent_layer": earliest, "layers": differences}


def _reference_logits(
    directory: str,
    quantization: str | None,
    context: list[int],
    prefill: int,
    diagnostic_label: str,
) -> Any:
    """Capture the exact independent reference rows and K/V used for a replay prefix."""
    import torch
    from integrations.reference import Reference

    if quantization == "fp8_per_tensor":
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16).eval()
        Reference.qwen3_fp8_per_tensor_vllm(model)
        Reference.qwen3_norms(model)
    else:
        from transformers import AutoConfig

        model = Reference.load(directory, AutoConfig.from_pretrained(directory))
    return (
        Reference.cached_logits(
            model,
            context,
            prefill=prefill,
            diagnostic_label=diagnostic_label,
        )
        .detach()
        .float()
        .cpu()
        .numpy()
        .copy()
    )


def _channel_full_prefill(directory: str, tokens: list[int]) -> tuple[Any, dict[str, Any]]:
    """Run the direct test's per-row W8A16 oracle in one full-prefix HF call."""
    import numpy as np
    import torch
    from integrations.reference import Reference
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16).eval()
    Reference.qwen3_fp8_per_channel_w8a16(model)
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
    logit_rows = []
    try:
        source = engine.Checkpoint(directory)
        decoder = engine.Decoder(source, batch_invariant=fixed, quantization=quantization)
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
            logit_rows.append(logits.to_host().numpy().copy())
            consumed += len(part)
        for token in generated[:target]:
            ids = engine.HostTensor([token], dtype="int32").to_hbm(device)
            request = engine.decoder.Request([blocks], consumed, ids, engine.decoder.Keep.ALL)
            logits = decoder.logits(weights, cache, [request])
            logit_rows.append(logits.to_host().numpy().copy())
            consumed += 1
        assert consumed == len(context) and logits is not None
        selected = -1 if fixed else target
        host_logits = np.concatenate(logit_rows, axis=0)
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
    summary["kv_comparison_interpretable"] = False
    summary["kv_comparison_status"] = "diagnostics disabled"
    output.mkdir(parents=True, exist_ok=True)
    channel_reference: Any = None
    if not fixed:
        assert channel_saved_actual is not None and channel_saved_expected is not None
        full_logits, full_kv = _channel_full_prefill(directory, prompt)
        channel_reference = full_kv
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
        assert full_kv.keys() == layers.keys()
        full_kv_difference = _layer_differences(layers, full_kv, len(prompt))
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

    diagnostics = os.environ.get("FURIOSA_OPT_LOGIT_DIAGNOSTICS")
    if diagnostics:
        diagnostic_dir = Path(diagnostics)
        if fixed:
            reference_label = f"{label}:replay:{artifact.stem}:{os.getpid()}"
            expected_logits = _reference_logits(
                directory,
                quantization,
                context,
                len(prompt),
                reference_label,
            )
            reference_positions = np.arange(len(prompt) - 1, len(context), dtype=np.int64)
            assert len(reference_positions) == len(expected_logits)
            reference_kv_path = _expected_kv(diagnostic_dir, reference_label, context)
            if reference_kv_path is None:
                summary["kv_comparison_status"] = "reference K/V capture unavailable"
            else:
                with np.load(reference_kv_path, allow_pickle=False) as expected_kv_file:
                    expected_kv = {name: expected_kv_file[name] for name in layers}
                summary["kv_comparison_interpretable"] = reproduced
                summary["kv_comparison_status"] = (
                    "reproduced replay" if reproduced else "replay drifted from saved actual logits"
                )
                summary["kv_difference"] = _layer_differences(
                    layers, expected_kv, target_position + 1
                )
                np.savez_compressed(
                    output / "expected-kv.npz",
                    input_ids=np.asarray(context, dtype=np.int64),
                    **expected_kv,
                )
            actual_scoring_logits = host_logits[reference_positions, : expected_logits.shape[1]]
            reference_full_logits = expected_logits
        else:
            assert channel_reference is not None
            reference_full_logits = full_logits
            reference_positions = np.arange(len(prompt), dtype=np.int64)
            actual_scoring_logits = host_logits[:, : reference_full_logits.shape[1]]
            assert actual_scoring_logits.shape == reference_full_logits.shape
            summary["kv_comparison_interpretable"] = True
            summary["kv_comparison_status"] = "single 33-token W8A16 prefill"
            summary["kv_difference"] = _layer_differences(layers, channel_reference, len(prompt))
            np.savez_compressed(
                output / "expected-kv.npz",
                input_ids=np.asarray(context, dtype=np.int64),
                **channel_reference,
            )
        row_tv = [
            float(np.abs(_probabilities(actual) - _probabilities(expected)).sum() / 2)
            for actual, expected in zip(actual_scoring_logits, reference_full_logits, strict=True)
        ]
        summary["diagnostic_full_logit_rows"] = len(host_logits)
        summary["diagnostic_reference_rows"] = len(reference_full_logits)
        summary["diagnostic_reference_positions"] = reference_positions.tolist()
        summary["diagnostic_engine_vs_reference_row_tv"] = row_tv
        np.savez_compressed(
            output / "full-logits.npz",
            engine_full_sequence=host_logits[:, : reference_full_logits.shape[1]],
            reference_scoring_rows=reference_full_logits,
            engine_input_ids=np.asarray(context, dtype=np.int64),
            reference_positions=reference_positions,
        )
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


def test_channel_layer_zero_attention_residual_probe() -> None:
    """Isolate the saved channel prefix's layer-zero attention branch in a scratch checkpoint."""
    import tempfile

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from integrations.reference import Reference
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    import furiosa_opt_engine as engine

    references = Path(
        os.environ.get("FURIOSA_OPT_REFERENCES", "/workspace/.cache/furiosa-opt-models")
    )
    root = references / "pr-66-fp8-replay"
    if not (root / "enable-channel-attention-probe").is_file():
        pytest.skip("channel attention probe is explicitly disabled")
    manifest = root / "manifest.json"
    assert manifest.is_file()
    matches = [
        root / name
        for name in json.loads(manifest.read_text())["artifacts"]
        if json.loads((root / name).with_suffix(".json").read_text()).get("label")
        == "channel-scaled:Qwen/Qwen3-0.6B"
    ]
    assert len(matches) == 1
    saved = json.loads(matches[0].with_suffix(".json").read_text())
    ids = [int(token) for token in saved["input_ids"]]
    assert ids == list(CHANNEL_PREFIX_IDS)
    revision = INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    checkpoint = Path(
        snapshot_download(
            "Qwen/Qwen3-0.6B",
            revision=revision,
            allow_patterns=["config.json", "model.safetensors"],
        )
    )
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["num_hidden_layers"] == 28 and config["hidden_size"] == 1024
    assert config["tie_word_embeddings"]
    output = root / "output" / "channel-attention-residual-probe"
    output.mkdir(parents=True, exist_ok=True)
    offset, width = 100000, 1024
    assert all(not offset <= token < offset + width for token in ids)

    with tempfile.TemporaryDirectory(prefix="channel-layer-zero-", dir=output) as temporary:
        fixture = Path(temporary)
        state = load_file(checkpoint / "model.safetensors")
        original_embeddings = state["model.embed_tokens.weight"][ids].clone()
        embedding = state["model.embed_tokens.weight"].clone()
        embedding[offset : offset + width] = torch.eye(width, dtype=embedding.dtype)
        state["model.embed_tokens.weight"] = embedding
        if "lm_head.weight" in state:
            state["lm_head.weight"] = embedding.clone()
        assert torch.equal(state["model.embed_tokens.weight"][ids], original_embeddings)
        # Every other attention/MLP branch returns zero. The layer-zero O projection alone
        # changes the residual, which the ordinary final norm and identity readout expose.
        for layer in range(config["num_hidden_layers"]):
            for name in ("self_attn.o_proj", "mlp.down_proj"):
                if layer == 0 and name == "self_attn.o_proj":
                    continue
                key = f"model.layers.{layer}.{name}.weight"
                state[key] = torch.zeros_like(state[key])
        save_file(state, fixture / "model.safetensors", metadata={"format": "pt"})
        (fixture / "config.json").write_text(json.dumps(config) + "\n")
        del state, embedding, original_embeddings

        reference = AutoModelForCausalLM.from_pretrained(fixture, dtype=torch.bfloat16).eval()
        Reference.qwen3_fp8_per_channel_w8a16(reference)
        Reference.qwen3_norms(reference)
        captured: dict[str, Any] = {}

        def final_norm(_module: Any, _inputs: Any, values: Any) -> None:
            captured["hidden"] = values[0].detach().float().cpu().numpy().copy()

        hook = reference.model.norm.register_forward_hook(final_norm)
        try:
            with torch.inference_mode():
                expected = (
                    reference(input_ids=torch.tensor([ids]), use_cache=True, logits_to_keep=0)
                    .logits[0]
                    .float()
                    .cpu()
                    .numpy()
                )
        finally:
            hook.remove()
        expected_hidden = captured["hidden"]
        assert expected_hidden.shape == (33, width)
        np.testing.assert_array_equal(expected[:, offset : offset + width], expected_hidden)
        del reference

        with Device.open(1) as lease:
            device = engine.Device(engine.Placement(lease.chips, range(8)))
            source = decoder = weights = cache = tokens = request = logits = None
            try:
                source = engine.Checkpoint(str(fixture))
                decoder = engine.Decoder(source, quantization="fp8_per_channel")
                weights = decoder.load(source, device)
                block = decoder.cache.pools[0].block
                blocks = list(range((len(ids) + block - 1) // block))
                cache = engine.decoder.Cache(decoder.cache, device, len(blocks))
                tokens = engine.HostTensor(ids, dtype="int32").to_hbm(device)
                request = engine.decoder.Request([blocks], 0, tokens, engine.decoder.Keep.ALL)
                logits = decoder.logits(weights, cache, [request])
                actual = logits.to_host().numpy().copy()
            finally:
                del logits, request, tokens, cache, weights, decoder, source, device
        assert actual.shape[0] == len(ids)
        actual_hidden = actual[:, offset : offset + width]
        assert actual_hidden.shape == expected_hidden.shape
        delta = actual_hidden - expected_hidden
        selected = [0, 1, 2, 6, 32]
        summary = {
            "checkpoint": "Qwen/Qwen3-0.6B",
            "revision": revision,
            "snapshot_commit": checkpoint.name,
            "input_ids": ids,
            "execution": "one 33-token full prefill on both sides",
            "fixture": "layer-zero attention O only; final norm and identity readout",
            "sampled_rows": selected,
            "rows": [
                {
                    "position": row,
                    "input_token_id": ids[row],
                    "max_abs": float(np.abs(delta[row]).max()),
                    "max_abs_dimension": int(np.abs(delta[row]).argmax()),
                    "engine_at_max_abs": float(actual_hidden[row, np.abs(delta[row]).argmax()]),
                    "reference_at_max_abs": float(
                        expected_hidden[row, np.abs(delta[row]).argmax()]
                    ),
                    "delta_at_max_abs": float(delta[row, np.abs(delta[row]).argmax()]),
                    "rms": float(np.sqrt(np.mean(delta[row].astype(np.float64) ** 2))),
                    "exact_fraction": float(np.mean(delta[row] == 0)),
                }
                for row in selected
            ],
            "all_rows_max_abs": float(np.abs(delta).max()),
            "all_rows_rms": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
        }
        np.savez_compressed(
            output / "matched-hidden.npz",
            input_ids=np.asarray(ids, dtype=np.int64),
            actual=actual_hidden,
            expected=expected_hidden,
            delta=delta,
        )
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary))


def test_online_fp8_layer_zero_boundary_probe() -> None:
    """Read the saved 0.6B prefix after layer-zero attention and after its MLP.

    This is a scratch-checkpoint diagnostic, never part of the ordinary NPU suite.
    Later layer branches are zeroed; an identity slice of the tied embedding
    exposes the final-norm output without changing any prompt embedding.
    """
    import tempfile

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from integrations.reference import Reference
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    import furiosa_opt_engine as engine

    references = Path(
        os.environ.get("FURIOSA_OPT_REFERENCES", "/workspace/.cache/furiosa-opt-models")
    )
    root = references / "pr-66-fp8-replay"
    if not (root / "enable-online-0.6b-layer-zero").is_file():
        pytest.skip("online 0.6B layer-zero probe is explicitly disabled")
    # Exact consumed prefix of the matched app01 replay on head 338fba96:
    # the 17-token colors prompt and its first four generated tokens.
    ids = [
        151644,
        872,
        198,
        675,
        2326,
        6028,
        7987,
        13,
        151645,
        198,
        151644,
        77091,
        198,
        151667,
        271,
        151668,
        271,
        19641,
        6028,
        7987,
        525,
    ]
    revision = INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    assert revision == "c1899de289a04d12100db370d81485cdf75e47ca"
    checkpoint = Path(
        snapshot_download(
            "Qwen/Qwen3-0.6B",
            revision=revision,
            allow_patterns=["config.json", "model.safetensors"],
        )
    )
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["num_hidden_layers"] == 28 and config["hidden_size"] == 1024
    assert config["tie_word_embeddings"]
    output = root / "output" / "online-0.6b-layer-zero"
    output.mkdir(parents=True, exist_ok=True)
    offset, width = 100000, 1024
    assert all(not offset <= token < offset + width for token in ids)
    results: dict[str, Any] = {}
    expected_hidden_parts: list[Any] = []

    with tempfile.TemporaryDirectory(prefix="online-layer-zero-", dir=output) as temporary:
        fixture = Path(temporary)
        (fixture / "config.json").write_text(json.dumps(config) + "\n")
        with Device.open(1) as lease:
            device = engine.Device(engine.Placement(lease.chips, range(8)))
            for mode in ("attention_only", "attention_and_mlp"):
                state = load_file(checkpoint / "model.safetensors")
                original_embeddings = state["model.embed_tokens.weight"][ids].clone()
                embedding = state["model.embed_tokens.weight"].clone()
                embedding[offset : offset + width] = torch.eye(width, dtype=embedding.dtype)
                state["model.embed_tokens.weight"] = embedding
                if "lm_head.weight" in state:
                    state["lm_head.weight"] = embedding.clone()
                assert torch.equal(state["model.embed_tokens.weight"][ids], original_embeddings)
                for layer in range(config["num_hidden_layers"]):
                    for name in ("self_attn.o_proj", "mlp.down_proj"):
                        if layer == 0 and (
                            name == "self_attn.o_proj"
                            or (name == "mlp.down_proj" and mode == "attention_and_mlp")
                        ):
                            continue
                        key = f"model.layers.{layer}.{name}.weight"
                        state[key] = torch.zeros_like(state[key])
                save_file(state, fixture / "model.safetensors", metadata={"format": "pt"})
                del state, embedding, original_embeddings

                reference = AutoModelForCausalLM.from_pretrained(
                    fixture, dtype=torch.bfloat16
                ).eval()
                Reference.qwen3_fp8_per_tensor_vllm(reference)
                Reference.qwen3_norms(reference)
                expected_parts = []
                expected_hidden_parts.clear()

                def final_norm(_module: Any, _inputs: Any, values: Any) -> None:
                    expected_hidden_parts.append(values[0].detach().float().cpu().numpy().copy())

                hook = reference.model.norm.register_forward_hook(final_norm)
                try:
                    cache = None
                    consumed = 0
                    with torch.inference_mode():
                        for size in (16, 1, 1, 1, 1, 1):
                            result = reference(
                                input_ids=torch.tensor([ids[consumed : consumed + size]]),
                                past_key_values=cache,
                                use_cache=True,
                                logits_to_keep=0,
                            )
                            cache = result.past_key_values
                            expected_parts.append(result.logits[0].float().cpu().numpy().copy())
                            consumed += size
                    assert consumed == len(ids)
                finally:
                    hook.remove()
                expected = np.concatenate(expected_parts)
                expected_hidden = np.concatenate(expected_hidden_parts)
                np.testing.assert_array_equal(expected[:, offset : offset + width], expected_hidden)
                del reference, cache, result, expected_parts

                source = decoder = weights = cache = tokens = request = logits = None
                actual_parts = []
                try:
                    source = engine.Checkpoint(str(fixture))
                    decoder = engine.Decoder(
                        source, batch_invariant=True, quantization="fp8_per_tensor"
                    )
                    weights = decoder.load(source, device)
                    block = decoder.cache.pools[0].block
                    blocks = list(range((len(ids) + block - 1) // block))
                    cache = engine.decoder.Cache(decoder.cache, device, len(blocks))
                    consumed = 0
                    for size in (16, 1, 1, 1, 1, 1):
                        tokens = engine.HostTensor(
                            ids[consumed : consumed + size], dtype="int32"
                        ).to_hbm(device)
                        request = engine.decoder.Request(
                            [blocks], consumed, tokens, engine.decoder.Keep.ALL
                        )
                        logits = decoder.logits(weights, cache, [request])
                        actual_parts.append(logits.to_host().numpy().copy())
                        consumed += size
                    assert consumed == len(ids)
                finally:
                    del logits, request, tokens, cache, weights, decoder, source
                actual = np.concatenate(actual_parts)
                actual_hidden = actual[:, offset : offset + width]
                assert actual_hidden.shape == expected_hidden.shape == (len(ids), width)
                delta = actual_hidden - expected_hidden
                selected = [0, 1, 4, 16, 17, 20]
                results[mode] = {
                    "max_abs": float(np.abs(delta).max()),
                    "rms": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
                    "sampled_rows": [
                        {
                            "position": row,
                            "max_abs": float(np.abs(delta[row]).max()),
                            "rms": float(np.sqrt(np.mean(delta[row].astype(np.float64) ** 2))),
                        }
                        for row in selected
                    ],
                }
                np.savez_compressed(
                    output / f"{mode}.npz",
                    input_ids=np.asarray(ids, dtype=np.int64),
                    actual=actual_hidden,
                    expected=expected_hidden,
                    delta=delta,
                )
            del device
    summary = {
        "checkpoint": "Qwen/Qwen3-0.6B",
        "revision": revision,
        "input_ids": ids,
        "execution": "17-token prompt in 16+1 calls, then four singleton decode calls",
        "readout": "scratch final norm and tied-embedding identity; later O/down branches zero",
        "modes": results,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def test_channel_layer_zero_query_weight_key_proxy() -> None:
    """Read query-weight results through the layer-zero K cache, eight heads per scratch load.

    This tests the Q weights, head norm and RoPE through K's projection geometry. A match
    cannot establish that the engine's separate 16-head Q projection is correct.
    """
    import tempfile

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from integrations.reference import Reference
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    import furiosa_opt_engine as engine

    references = Path(
        os.environ.get("FURIOSA_OPT_REFERENCES", "/workspace/.cache/furiosa-opt-models")
    )
    root = references / "pr-66-fp8-replay"
    if not (root / "enable-channel-query-proxy").is_file():
        pytest.skip("channel query-weight proxy is explicitly disabled")
    manifest = root / "manifest.json"
    assert manifest.is_file()
    matches = [
        root / name
        for name in json.loads(manifest.read_text())["artifacts"]
        if json.loads((root / name).with_suffix(".json").read_text()).get("label")
        == "channel-scaled:Qwen/Qwen3-0.6B"
    ]
    assert len(matches) == 1
    ids = [
        int(token) for token in json.loads(matches[0].with_suffix(".json").read_text())["input_ids"]
    ]
    assert ids == list(CHANNEL_PREFIX_IDS)

    # The saved HF hook writes [batch, row, query head, feature]. Check the copied
    # sidecar against a fresh, pinned layer-zero HF calculation before using it.
    sidecars = [
        path.with_suffix(".npz")
        for path in root.glob("hf-layer0-*.json")
        if json.loads(path.read_text()).get("label") == "channel-scaled:Qwen/Qwen3-0.6B:HF-layer0"
        and json.loads(path.read_text()).get("input_ids") == ids
    ]
    assert len(sidecars) == 1 and sidecars[0].is_file(), (
        "copy the saved hf-layer0-*.json/.npz pair beside the replay manifest"
    )
    with np.load(sidecars[0], allow_pickle=False) as captured:
        assert captured["rotated_query"].shape == (1, 33, 16, 128)
        np.testing.assert_array_equal(captured["input_ids"], ids)
        saved_query = captured["rotated_query"][0].copy()

    revision = INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    checkpoint = Path(
        snapshot_download(
            "Qwen/Qwen3-0.6B",
            revision=revision,
            allow_patterns=["config.json", "model.safetensors"],
        )
    )
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["num_attention_heads"] == 16
    assert config["num_key_value_heads"] == 8 and config["head_dim"] == 128
    assert config["hidden_size"] == 1024 and len(ids) == 33
    reference = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).eval()
    Reference.qwen3_fp8_per_channel_w8a16(reference)
    Reference.qwen3_norms(reference)
    with torch.inference_mode():
        embedded = reference.model.embed_tokens(torch.tensor([ids]))
        layer = reference.model.layers[0]
        normalized = layer.input_layernorm(embedded)
        query = layer.self_attn.q_norm(
            layer.self_attn.q_proj(normalized).reshape(1, len(ids), 16, 128)
        ).transpose(1, 2)
        cosine, sine = reference.model.rotary_emb(embedded, torch.arange(len(ids)).unsqueeze(0))
        fresh_query = (
            Reference.qwen3_rotary(query, query, cosine, sine)[0]
            .transpose(1, 2)
            .float()
            .cpu()
            .numpy()
            .copy()[0]
        )
    np.testing.assert_array_equal(fresh_query, saved_query)
    del reference, embedded, layer, normalized, query, cosine, sine, fresh_query

    output = root / "output" / "channel-query-weight-key-proxy"
    output.mkdir(parents=True, exist_ok=True)
    actual_query_proxy = np.empty_like(saved_query)
    with tempfile.TemporaryDirectory(prefix="channel-q-through-k-", dir=output) as temporary:
        fixture = Path(temporary)
        (fixture / "config.json").write_text(json.dumps(config) + "\n")
        state = load_file(checkpoint / "model.safetensors")
        query_weight = state["model.layers.0.self_attn.q_proj.weight"]
        assert query_weight.shape == (2048, 1024)
        with Device.open(1) as lease:
            for half in range(2):
                state["model.layers.0.self_attn.k_proj.weight"] = query_weight[
                    half * 1024 : (half + 1) * 1024
                ].clone()
                state["model.layers.0.self_attn.k_norm.weight"] = state[
                    "model.layers.0.self_attn.q_norm.weight"
                ].clone()
                save_file(state, fixture / "model.safetensors", metadata={"format": "pt"})
                device = engine.Device(engine.Placement(lease.chips, range(8)))
                source = decoder = weights = cache = tokens = request = logits = visible = host = (
                    None
                )
                try:
                    source = engine.Checkpoint(str(fixture))
                    decoder = engine.Decoder(source, quantization="fp8_per_channel")
                    weights = decoder.load(source, device)
                    block = decoder.cache.pools[0].block
                    blocks = list(range((len(ids) + block - 1) // block))
                    cache = engine.decoder.Cache(decoder.cache, device, len(blocks))
                    tokens = engine.HostTensor(ids, dtype="int32").to_hbm(device)
                    request = engine.decoder.Request([blocks], 0, tokens, engine.decoder.Keep.ALL)
                    logits = decoder.logits(weights, cache, [request])
                    stride = 2 * 8 * 128 * 2
                    assert all(pool.bytes == pool.block * stride for pool in cache.spec.pools)
                    visible = cache.layers[0].slice(0, len(ids) * stride)
                    host = engine.HostBuffer(len(visible))
                    visible.to_host(host).wait()
                    words = np.frombuffer(host, dtype="<u2").copy()
                    key = (
                        (words.astype(np.uint32) << 16)
                        .view(np.float32)
                        .reshape(len(ids), 2, 8, 128)[:, 0]
                    )
                    actual_query_proxy[:, half * 8 : (half + 1) * 8] = key
                finally:
                    del (
                        host,
                        visible,
                        logits,
                        request,
                        tokens,
                        cache,
                        weights,
                        decoder,
                        source,
                        device,
                    )
                (fixture / "model.safetensors").unlink()

    delta = actual_query_proxy - saved_query
    selected = [0, 1, 2, 6, 32]
    summary = {
        "checkpoint": "Qwen/Qwen3-0.6B",
        "revision": revision,
        "snapshot_commit": checkpoint.name,
        "saved_sidecar": str(sidecars[0]),
        "saved_sidecar_matches_fresh_pinned_hf_query": True,
        "input_ids": ids,
        "execution": "one 33-token full prefill for each of two eight-head K proxies",
        "head_mapping": "K heads 0..7 map to original Q heads 0..7, then 8..15",
        "limitation": (
            "Q weights and q_norm through K projection; original Q tiling is not observed"
        ),
        "sampled_rows": selected,
        "rows": [
            {
                "position": row,
                "input_token_id": ids[row],
                "max_abs": float(np.abs(delta[row]).max()),
                "max_abs_head_feature": [
                    int(x) for x in np.unravel_index(np.abs(delta[row]).argmax(), (16, 128))
                ],
                "engine_at_max_abs": float(
                    actual_query_proxy[row].flat[np.abs(delta[row]).argmax()]
                ),
                "reference_at_max_abs": float(saved_query[row].flat[np.abs(delta[row]).argmax()]),
                "rms": float(np.sqrt(np.mean(delta[row].astype(np.float64) ** 2))),
            }
            for row in selected
        ],
        "all_rows_max_abs": float(np.abs(delta).max()),
        "all_rows_rms": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
    }
    np.savez_compressed(
        output / "matched-query-proxy.npz",
        input_ids=np.asarray(ids, dtype=np.int64),
        engine_proxy=actual_query_proxy,
        reference=saved_query,
        delta=delta,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def test_channel_layer_zero_context_selector() -> None:
    """Bound the actual pre-O context through a scratch selector and final-norm readout."""
    import tempfile

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from integrations.reference import Reference
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    import furiosa_opt_engine as engine

    references = Path(
        os.environ.get("FURIOSA_OPT_REFERENCES", "/workspace/.cache/furiosa-opt-models")
    )
    root = references / "pr-66-fp8-replay"
    if not (root / "enable-channel-context-selector").is_file():
        pytest.skip("channel context selector is explicitly disabled")
    manifest = root / "manifest.json"
    assert manifest.is_file()
    matches = [
        root / name
        for name in json.loads(manifest.read_text())["artifacts"]
        if json.loads((root / name).with_suffix(".json").read_text()).get("label")
        == "channel-scaled:Qwen/Qwen3-0.6B"
    ]
    assert len(matches) == 1
    ids = [
        int(token) for token in json.loads(matches[0].with_suffix(".json").read_text())["input_ids"]
    ]
    assert ids == list(CHANNEL_PREFIX_IDS)
    sidecars = [
        path.with_suffix(".npz")
        for path in root.glob("hf-layer0-*.json")
        if json.loads(path.read_text()).get("label") == "channel-scaled:Qwen/Qwen3-0.6B:HF-layer0"
        and json.loads(path.read_text()).get("input_ids") == ids
    ]
    assert len(sidecars) == 1 and sidecars[0].is_file(), (
        "copy the saved hf-layer0-*.json/.npz pair beside the replay manifest"
    )
    with np.load(sidecars[0], allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["input_ids"], ids)
        assert saved["attention_output"].shape == (1, 33, 2048)
        saved_context = saved["attention_output"][0].copy()

    revision = INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    checkpoint = Path(
        snapshot_download(
            "Qwen/Qwen3-0.6B",
            revision=revision,
            allow_patterns=["config.json", "model.safetensors"],
        )
    )
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["num_hidden_layers"] == 28 and config["hidden_size"] == 1024
    assert config["tie_word_embeddings"] and len(ids) == 33
    # The first sixteen dimensions of each query head cover every head with one
    # 256-coordinate selector. The remaining 768 residual coordinates determine
    # the final RMS normalization scale without receiving an attention branch.
    features = np.asarray([head * 128 + dim for head in range(16) for dim in range(16)])
    offset, width = 100000, 1024
    assert all(not offset <= token < offset + width for token in ids)
    output = root / "output" / "channel-context-selector"
    output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="channel-context-selector-", dir=output) as temporary:
        fixture = Path(temporary)
        state = load_file(checkpoint / "model.safetensors")
        embedding = state["model.embed_tokens.weight"].clone()
        original_rows = embedding[ids].float().numpy().copy()
        final_gain = state["model.norm.weight"].float().numpy().copy()
        embedding[offset : offset + width] = torch.eye(width, dtype=embedding.dtype)
        state["model.embed_tokens.weight"] = embedding
        if "lm_head.weight" in state:
            state["lm_head.weight"] = embedding.clone()
        selector = torch.zeros_like(state["model.layers.0.self_attn.o_proj.weight"])
        selector[torch.arange(len(features)), torch.from_numpy(features)] = 1
        state["model.layers.0.self_attn.o_proj.weight"] = selector
        for layer in range(config["num_hidden_layers"]):
            if layer:
                key = f"model.layers.{layer}.self_attn.o_proj.weight"
                state[key] = torch.zeros_like(state[key])
            key = f"model.layers.{layer}.mlp.down_proj.weight"
            state[key] = torch.zeros_like(state[key])
        save_file(state, fixture / "model.safetensors", metadata={"format": "pt"})
        (fixture / "config.json").write_text(json.dumps(config) + "\n")
        del state, embedding, selector

        reference = AutoModelForCausalLM.from_pretrained(fixture, dtype=torch.bfloat16).eval()
        Reference.qwen3_fp8_per_channel_w8a16(reference)
        Reference.qwen3_norms(reference)
        restored_selector = reference.model.layers[0].self_attn.o_proj.weight.detach()
        assert torch.equal(
            restored_selector[torch.arange(len(features)), torch.from_numpy(features)],
            torch.ones(len(features), dtype=torch.bfloat16),
        )
        assert torch.count_nonzero(restored_selector) == len(features)
        captured: dict[str, Any] = {}

        def pre_o(_module: Any, inputs: Any) -> None:
            captured["context"] = inputs[0][0].detach().float().cpu().numpy().copy()

        def final_norm(_module: Any, _inputs: Any, values: Any) -> None:
            captured["hidden"] = values[0].detach().float().cpu().numpy().copy()

        hooks = [
            reference.model.layers[0].self_attn.o_proj.register_forward_pre_hook(pre_o),
            reference.model.norm.register_forward_hook(final_norm),
        ]
        try:
            with torch.inference_mode():
                expected_logits = (
                    reference(input_ids=torch.tensor([ids]), use_cache=True, logits_to_keep=0)
                    .logits[0]
                    .float()
                    .cpu()
                    .numpy()
                )
        finally:
            for hook in hooks:
                hook.remove()
        np.testing.assert_array_equal(captured["context"], saved_context)
        expected_hidden = captured["hidden"]
        assert expected_hidden.shape == (len(ids), width)
        np.testing.assert_array_equal(expected_logits[:, offset : offset + width], expected_hidden)
        del reference

        with Device.open(1) as lease:
            device = engine.Device(engine.Placement(lease.chips, range(8)))
            source = decoder = weights = cache = tokens = request = logits = None
            try:
                source = engine.Checkpoint(str(fixture))
                decoder = engine.Decoder(source, quantization="fp8_per_channel")
                weights = decoder.load(source, device)
                block = decoder.cache.pools[0].block
                blocks = list(range((len(ids) + block - 1) // block))
                cache = engine.decoder.Cache(decoder.cache, device, len(blocks))
                tokens = engine.HostTensor(ids, dtype="int32").to_hbm(device)
                request = engine.decoder.Request([blocks], 0, tokens, engine.decoder.Keep.ALL)
                logits = decoder.logits(weights, cache, [request])
                actual_logits = logits.to_host().numpy().copy()
            finally:
                del logits, request, tokens, cache, weights, decoder, source, device
        actual_hidden = actual_logits[:, offset : offset + width]
        assert actual_hidden.shape == expected_hidden.shape

    # A BF16 result y bounds its pre-round value between the midpoints to its
    # neighboring BF16 values. Untouched coordinates have x=embedding, so their
    # y bounds intersect to give a per-row inverse-RMS interval. Widen by 4e-6
    # for the two FP32 products and inverse-root arithmetic; this bound is
    # conditional on that arithmetic error and exact selector restoration.
    def rounded_bounds(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        low = torch.nextafter(values, torch.full_like(values, float("-inf"))).float()
        high = torch.nextafter(values, torch.full_like(values, float("inf"))).float()
        return (values.float() + low) / 2, (values.float() + high) / 2

    actual = torch.from_numpy(actual_hidden).to(torch.bfloat16)
    embedded = torch.from_numpy(original_rows)
    gain = torch.from_numpy(final_gain)
    lower = torch.empty((len(ids), len(features)), dtype=torch.float32)
    upper = torch.empty_like(lower)
    inverse_intervals: list[list[float]] = []
    inverse_valid = []
    for row in range(len(ids)):
        unaffected = actual[row, len(features) :].abs()
        denominator = (embedded[row, len(features) :] * gain[len(features) :]).abs()
        usable = (unaffected.float() > 0) & (denominator > 1e-9)
        rounded_low, rounded_high = rounded_bounds(unaffected)
        inverse_low = ((rounded_low[usable] / denominator[usable]) * (1 - 4e-6)).max()
        inverse_high = ((rounded_high[usable] / denominator[usable]) * (1 + 4e-6)).min()
        valid = bool(inverse_low <= inverse_high)
        inverse_valid.append(valid)
        inverse_intervals.append([float(inverse_low), float(inverse_high)])
        if not valid:
            lower[row].fill_(float("nan"))
            upper[row].fill_(float("nan"))
            continue
        ylow, yhigh = rounded_bounds(actual[row, : len(features)])
        divisor = gain[: len(features)]
        possible = torch.stack(
            (
                ylow / (divisor * inverse_low),
                ylow / (divisor * inverse_high),
                yhigh / (divisor * inverse_low),
                yhigh / (divisor * inverse_high),
            )
        )
        xlow, xhigh = possible.min(0).values, possible.max(0).values
        half_ulp = torch.zeros_like(xlow)
        for endpoint in (xlow, xhigh):
            rounded = endpoint.to(torch.bfloat16)
            previous = torch.nextafter(rounded, torch.full_like(rounded, float("-inf"))).float()
            following = torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).float()
            half_ulp = torch.maximum(
                half_ulp,
                torch.maximum(
                    (rounded.float() - previous).abs(), (following - rounded.float()).abs()
                )
                / 2,
            )
        arithmetic_margin = 4e-6 * torch.maximum(xlow.abs(), xhigh.abs())
        lower[row] = xlow - half_ulp - arithmetic_margin - embedded[row, : len(features)]
        upper[row] = xhigh + half_ulp + arithmetic_margin - embedded[row, : len(features)]

    expected_context = torch.from_numpy(saved_context[:, features])
    separation = torch.maximum(lower - expected_context, expected_context - upper).clamp_min(0)
    hidden_delta = actual_hidden - expected_hidden
    selected = [0, 1, 2, 6, 32]
    summary = {
        "checkpoint": "Qwen/Qwen3-0.6B",
        "revision": revision,
        "snapshot_commit": checkpoint.name,
        "input_ids": ids,
        "execution": "one matched 33-token full prefill; only layer-zero sparse O retained",
        "feature_mapping": "output row 16*head+dim selects context feature 128*head+dim",
        "selected_features": features.tolist(),
        "inverse_rms_intervals": inverse_intervals,
        "inverse_intervals_valid": all(inverse_valid),
        "bound_assumption": "BF16 rounding; FP32 arithmetic relative error <=4e-6; exact selector",
        "interpretation": (
            "positive separation excludes HF context under the stated bound; zero is inconclusive"
        ),
        "rows": [
            {
                "position": row,
                "input_token_id": ids[row],
                "inverse_interval_valid": inverse_valid[row],
                "hidden_max_abs": float(np.abs(hidden_delta[row]).max()),
                "hidden_rms": float(np.sqrt(np.mean(hidden_delta[row].astype(np.float64) ** 2))),
                "untouched_hidden_max_abs": float(np.abs(hidden_delta[row, len(features) :]).max()),
                "context_bound_max_width": (
                    float((upper[row] - lower[row]).max()) if inverse_valid[row] else None
                ),
                "context_max_separation": (
                    float(separation[row].max()) if inverse_valid[row] else None
                ),
                "context_features_excluding_hf": (
                    int((separation[row] > 0).sum()) if inverse_valid[row] else None
                ),
            }
            for row in selected
        ],
    }
    np.savez_compressed(
        output / "matched-context-selector.npz",
        input_ids=np.asarray(ids, dtype=np.int64),
        selected_features=features,
        actual_hidden=actual_hidden,
        expected_hidden=expected_hidden,
        expected_context=expected_context.numpy(),
        context_lower=lower.numpy(),
        context_upper=upper.numpy(),
        context_separation=separation.numpy(),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
