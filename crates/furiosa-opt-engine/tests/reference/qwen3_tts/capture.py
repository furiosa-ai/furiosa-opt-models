#!/usr/bin/env python3
"""Capture the Qwen3-TTS Rust device-test references from the pinned HF checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import snapshot_download
from qwen_tts import Qwen3TTSModel
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
from safetensors.torch import load_file, save_file

REPOSITORY = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
REVISION = "fd4b254389122332181a7c3db7f27e918eec64e3"
REFERENCE_TAG = "Qwen--Qwen3-TTS-12Hz-1.7B-Base@fd4b254"
SAMPLE_RATE = 24_000
TEXT = "Hello, this is a test."


def waveform(seconds: float) -> np.ndarray:
    """A fixed, speech-like chirp with harmonics; no external audio asset is needed."""
    count = round(seconds * SAMPLE_RATE)
    time = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    phase = 2.0 * math.pi * (135.0 * time + 18.0 * time * time)
    signal = 0.12 * np.sin(phase) + 0.035 * np.sin(2.0 * phase + 0.3)
    return signal.astype(np.float32)


def tensor_of(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)) and output:
        return tensor_of(output[0])
    raise TypeError(f"reference hook received {type(output).__name__}, not a tensor")


def capture(module: torch.nn.Module, values: list[torch.Tensor]) -> Any:
    def hook(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        values.append(tensor_of(output).detach().to(device="cpu"))

    return module.register_forward_hook(hook)


def save(path: Path, tensors: dict[str, torch.Tensor], *, merge: bool = False) -> None:
    cpu = {name: value.detach().contiguous().cpu() for name, value in tensors.items()}
    if merge and path.exists():
        existing = load_file(str(path), device="cpu")
        existing.update(cpu)
        cpu = existing
    save_file(cpu, str(path))


def rows(value: torch.Tensor) -> torch.Tensor:
    """Convert a batch-one channel-first activation into the tests' row-major layout."""
    if value.ndim == 3 and value.shape[0] == 1:
        return value[0].transpose(0, 1).contiguous()
    return value.squeeze(0).contiguous()


def capture_speaker(model: Any, audio: np.ndarray, destination: Path) -> None:
    source = torch.from_numpy(audio).unsqueeze(0)
    mels = mel_spectrogram(
        source,
        n_fft=1024,
        num_mels=128,
        sampling_rate=SAMPLE_RATE,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12_000,
    ).transpose(1, 2)
    encoder = model.model.speaker_encoder

    def run(dtype: torch.dtype) -> dict[str, torch.Tensor]:
        seen: dict[str, list[torch.Tensor]] = {
            **{f"block{i}": [] for i in range(len(encoder.blocks))},
            "mfa": [],
            "pooled": [],
            "embedding": [],
        }
        hooks = [capture(block, seen[f"block{i}"]) for i, block in enumerate(encoder.blocks)]
        hooks.extend(
            [
                capture(encoder.mfa, seen["mfa"]),
                capture(encoder.asp, seen["pooled"]),
                capture(encoder.fc, seen["embedding"]),
            ]
        )
        try:
            with torch.inference_mode():
                encoder(mels.to(dtype=dtype))
        finally:
            for hook in hooks:
                hook.remove()
        return {name: values[0] for name, values in seen.items()}

    f32 = run(torch.float32)
    encoder.to(dtype=torch.bfloat16)
    bf16 = run(torch.bfloat16)
    encoder.to(dtype=torch.float32)

    stages: dict[str, torch.Tensor] = {"mels": mels[0].float()}
    for name in f32:
        stages[f"{name}_f32"] = rows(f32[name]).float()
        stages[f"{name}_bf16"] = rows(bf16[name]).to(torch.bfloat16)
    save(destination / "speaker.safetensors", stages)


def capture_encoder(model: Any, audio: np.ndarray, destination: Path) -> torch.Tensor:
    tokenizer = model.model.speech_tokenizer
    # qwen-tts 0.1.1 keeps the AutoModel under the tokenizer wrapper's `.model` field.
    mimi = tokenizer.model.encoder
    indexes = (0, 1, 3, 4, 6, 7, 9, 10, 12)

    def run() -> tuple[dict[str, torch.Tensor], Any]:
        seen: dict[str, list[torch.Tensor]] = {
            **{f"layer{i}": [] for i in indexes},
            "seanet": [],
            "transformer": [],
            "downsampled": [],
        }
        hooks = [capture(mimi.encoder.layers[index], seen[f"layer{index}"]) for index in indexes]
        hooks.extend(
            [
                capture(mimi.encoder, seen["seanet"]),
                capture(mimi.encoder_transformer, seen["transformer"]),
                capture(mimi.downsample, seen["downsampled"]),
            ]
        )
        try:
            with torch.inference_mode():
                encoded = tokenizer.encode([audio], sr=SAMPLE_RATE)
        finally:
            for hook in hooks:
                hook.remove()
        return {name: values[0] for name, values in seen.items()}, encoded

    # The independent FP32 run supplies the codebook-disagreement oracle. Its intermediate
    # activations are not assertion inputs, so retain only the BF16 stage expectations below.
    _, encoded = run()
    tokenizer.model.to(dtype=torch.bfloat16)
    try:
        bf16, encoded_bf16 = run()
    finally:
        tokenizer.model.to(dtype=torch.float32)

    stages = {"audio": torch.from_numpy(audio)}
    for name, value in bf16.items():
        stages[f"{name}_bf16"] = (
            value.squeeze(0).to(torch.bfloat16)
            if name == "transformer"
            else rows(value).to(torch.bfloat16)
        )
    codes = encoded.audio_codes[0].to(torch.int32).cpu()
    codes_bf16 = encoded_bf16.audio_codes[0].to(torch.int32).cpu()
    stages["codes"] = codes
    stages["codes_bf16"] = codes_bf16
    save(destination / "encoder.safetensors", stages)
    return codes.to(torch.int64)


def capture_codec(model: Any, codes: torch.Tensor, destination: Path) -> None:
    decoder = model.model.speech_tokenizer.model.decoder
    input_codes = codes.unsqueeze(0).transpose(1, 2).contiguous()
    names = (
        "pre_conv",
        "pre_transformer",
        "upsample0",
        "upsample1",
        *(f"decoder{i}" for i in range(5)),
    )

    def run() -> dict[str, torch.Tensor]:
        seen: dict[str, list[torch.Tensor]] = {name: [] for name in names}
        hooks = [
            capture(decoder.pre_conv, seen["pre_conv"]),
            capture(decoder.pre_transformer, seen["pre_transformer"]),
            capture(decoder.upsample[0][1], seen["upsample0"]),
            capture(decoder.upsample[1][1], seen["upsample1"]),
        ]
        hooks.extend(capture(decoder.decoder[index], seen[f"decoder{index}"]) for index in range(5))
        try:
            with torch.inference_mode():
                quantized = decoder.quantizer.decode(input_codes)
                decoded = decoder(input_codes)
        finally:
            for hook in hooks:
                hook.remove()

        stages = {"quantized": rows(quantized)}
        for name, values in seen.items():
            value = values[0]
            if name == "pre_transformer":
                stages[name] = value.squeeze(0)
            else:
                stages[name] = rows(value)
        # The device comparisons use rows by channels, including the waveform.
        stages["wav"] = decoded.squeeze(0).squeeze(0).unsqueeze(-1)
        return stages

    stages = {name: value.float() for name, value in run().items()}
    decoder.to(dtype=torch.bfloat16)
    try:
        stages.update({f"{name}_bf16": value.to(torch.bfloat16) for name, value in run().items()})
    finally:
        decoder.to(dtype=torch.float32)
    save(destination / "codec.safetensors", stages)


@torch.inference_mode()
def capture_talker(
    model: Any, audio: np.ndarray, destination: Path, *, suffix: str = ""
) -> torch.Tensor:
    wrapper = model
    conditional = wrapper.model
    talker = conditional.talker
    input_ids = wrapper._tokenize_texts([wrapper._build_assistant_text(TEXT)])[0].to("cpu")
    speaker_embedding = conditional.extract_speaker_embedding(audio=audio, sr=SAMPLE_RATE)

    prompt = {
        "ref_code": [None],
        "ref_spk_embedding": [speaker_embedding],
        "x_vector_only_mode": [True],
        "icl_mode": [False],
    }
    first_logits: list[torch.Tensor] = []
    rest_logits: list[torch.Tensor] = []
    hooks = [capture(talker.codec_head, first_logits)]
    hooks.extend(capture(head, rest_logits) for head in talker.code_predictor.lm_head)
    try:
        with torch.inference_mode():
            codes_list, hidden_list = conditional.generate(
                input_ids=[input_ids],
                voice_clone_prompt=prompt,
                languages=["English"],
                non_streaming_mode=False,
                max_new_tokens=4,
                do_sample=False,
                top_k=1,
                top_p=1.0,
                temperature=1.0,
                subtalker_dosample=False,
                subtalker_top_k=1,
                subtalker_top_p=1.0,
                subtalker_temperature=1.0,
                repetition_penalty=1.0,
            )
    finally:
        for hook in hooks:
            hook.remove()

    codes = codes_list[0].to(torch.int64).cpu()
    hidden = hidden_list[0].detach().cpu()
    frame_count = codes.shape[0]
    if frame_count == 0:
        raise RuntimeError("pinned checkpoint generated no speech-code frames")
    if codes.ndim != 2 or codes.shape[1] != 16:
        raise RuntimeError(f"expected [frames, 16] TTS codes, got {tuple(codes.shape)}")
    if tuple(hidden.shape) != (frame_count, talker.config.hidden_size):
        raise RuntimeError(
            f"expected [{frame_count}, {talker.config.hidden_size}] talker hidden rows, "
            f"got {tuple(hidden.shape)}"
        )

    config = conditional.config
    token_config = config.talker_config
    ids = input_ids.to(torch.int64)
    text_embedding = talker.get_text_embeddings()
    codec_embedding = talker.get_input_embeddings()

    def project_text(values: torch.Tensor) -> torch.Tensor:
        return talker.text_projection(text_embedding(values))

    special = torch.tensor(
        [[config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id]],
        dtype=torch.long,
    )
    tts_bos, tts_eos, tts_pad = project_text(special).chunk(3, dim=1)
    trailing = torch.cat((project_text(ids[:, 4:-5]), tts_eos), dim=1)

    language = token_config.codec_language_id["english"]
    codec_prefill = torch.tensor(
        [
            [
                token_config.codec_think_id,
                token_config.codec_think_bos_id,
                language,
                token_config.codec_think_eos_id,
            ]
        ],
        dtype=torch.long,
    )
    codec_tail = torch.tensor(
        [[token_config.codec_pad_id, token_config.codec_bos_id]], dtype=torch.long
    )
    codec_rows = codec_embedding(torch.cat((codec_prefill, codec_tail), dim=1))
    speaker = speaker_embedding.reshape(1, 1, -1)
    codec_rows = torch.cat((codec_rows[:, :4], speaker, codec_rows[:, 4:]), dim=1)
    prefill_text = torch.cat(
        (
            project_text(ids[:, :3]),
            torch.cat((tts_pad.expand(-1, codec_rows.shape[1] - 2, -1), tts_bos), dim=1)
            + codec_rows[:, :-1],
            project_text(ids[:, 3:4]) + codec_rows[:, -1:],
        ),
        dim=1,
    )
    if prefill_text.shape[1] != 10:
        raise RuntimeError(f"expected ten TTS prefill rows, got {prefill_text.shape[1]}")

    frame_rows = []
    predictor_embeddings = talker.code_predictor.get_input_embeddings()
    for index, frame in enumerate(codes):
        embeddings = [codec_embedding(frame[:1].view(1, 1))]
        embeddings.extend(
            predictor_embeddings[group - 1](frame[group : group + 1].view(1, 1))
            for group in range(1, frame.shape[0])
        )
        row = torch.cat(embeddings, dim=1).sum(dim=1, keepdim=True)
        row = row + (trailing[:, index : index + 1] if index < trailing.shape[1] else tts_pad)
        frame_rows.append(row)
    talker_inputs = torch.cat((prefill_text, *frame_rows), dim=1).squeeze(0)
    if talker_inputs.shape != (10 + frame_count, talker.config.hidden_size):
        raise RuntimeError(f"unexpected talker input shape {tuple(talker_inputs.shape)}")

    first = torch.stack([tensor.reshape(-1, tensor.shape[-1])[-1] for tensor in first_logits])
    if len(first) < frame_count:
        raise RuntimeError(f"captured {len(first)} talker-score rows for {frame_count} code frames")
    first = first[:frame_count]
    rest = torch.stack([tensor.reshape(-1, tensor.shape[-1])[-1] for tensor in rest_logits])
    if len(rest) < frame_count * 15:
        raise RuntimeError(
            f"captured {len(rest)} code-predictor score rows for {frame_count} code frames"
        )
    rest = rest[: frame_count * 15].reshape(frame_count, 15, -1)

    if suffix:
        input_tensors = {"talker_inputs_bf16": talker_inputs.to(torch.bfloat16)}
        output_tensors = {
            "codes_bf16": codes.to(torch.int32),
            "first_scores_bf16": first.to(torch.bfloat16),
            "rest_scores_bf16": rest.to(torch.bfloat16),
            "talker_hidden_bf16": hidden.to(torch.bfloat16),
        }
        text_tensors = {
            "trailing_bf16": trailing.squeeze(0).to(torch.bfloat16),
            "tts_bos_bf16": tts_bos.squeeze(0).squeeze(0).to(torch.bfloat16),
            "tts_pad_bf16": tts_pad.squeeze(0).squeeze(0).to(torch.bfloat16),
        }
    else:
        input_tensors = {"prefill": torch.tensor([prefill_text.shape[1]], dtype=torch.int32)}
        output_tensors = {
            "codes": codes.to(torch.int32),
            "first_scores": first.float(),
        }
        text_tensors = {"text_ids": ids.squeeze(0).to(torch.int32)}
    save(destination / "inputs.safetensors", input_tensors, merge=bool(suffix))
    save(destination / "outputs.safetensors", output_tensors, merge=bool(suffix))
    save(destination / "text.safetensors", text_tensors, merge=bool(suffix))
    return codes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="reference tag directory")
    parser.add_argument(
        "--cache-dir", type=Path, help="Hugging Face Hub cache directory, normally $HF_HOME/hub"
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    args.output.mkdir(parents=True, exist_ok=True)
    model_directory = snapshot_download(
        REPOSITORY,
        revision=REVISION,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
        local_files_only=True,
    )
    model = Qwen3TTSModel.from_pretrained(
        model_directory,
        local_files_only=True,
        device_map="cpu",
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.model.eval()
    # The qwen-tts tokenizer is a plain wrapper, so its AutoModel is not covered by eval() above.
    model.model.speech_tokenizer.model.eval()

    # Keep every intermediate stage comparison while keeping checked-in test data compact. The
    # speaker encoder still sees dozens of frames, and the speech tokenizer still sees multiple
    # codec frames, which exercises their temporal paths without storing minutes of activations.
    voice = waveform(0.5)
    source = waveform(0.5)
    codes = capture_talker(model, voice, args.output)
    capture_codec(model, codes, args.output)
    capture_speaker(model, voice, args.output)
    # Encoder's BF16 pass mutates tokenizer weights to their device precision in place, so keep it
    # last after the FP32 codec and speaker references have been captured.
    capture_encoder(model, source, args.output)

    # The serving decoder loads BF16 weights, so keep a matching BF16 generation oracle alongside
    # the FP32 reference. This pass also extracts the speaker embedding with BF16 weights.
    model.model.to(dtype=torch.bfloat16)
    try:
        capture_talker(model, voice, args.output, suffix="_bf16")
    finally:
        model.model.to(dtype=torch.float32)

    capture_copy = args.output / "capture.py"
    capture_copy.write_text(Path(__file__).read_text())
    freeze = "\n".join(
        sorted(
            f"{distribution.metadata['Name']}=={distribution.version}"
            for distribution in importlib.metadata.distributions()
            if distribution.metadata.get("Name")
        )
    )
    (args.output / "freeze.txt").write_text(freeze + "\n")
    manifest = {
        "tag": f"references/{REFERENCE_TAG}",
        "model": REPOSITORY,
        "revision": REVISION,
        "waveform": {
            "kind": "float32 chirp: 135 Hz + 18 Hz/s sweep and second harmonic",
            "sample_rate": SAMPLE_RATE,
            "speaker_seconds": 0.5,
            "speech_tokenizer_seconds": 0.5,
        },
        "capture_command": " ".join([sys.executable, *sys.argv]),
        "software": {
            name: importlib.metadata.version(name)
            for name in (
                "qwen-tts",
                "transformers",
                "torch",
                "torchaudio",
                "numpy",
                "safetensors",
                "huggingface-hub",
                "accelerate",
                "einops",
                "librosa",
                "soundfile",
                "sox",
                "onnxruntime",
                "gradio",
            )
        },
        "python": sys.version.split()[0],
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(
                [*args.output.glob("*.safetensors"), capture_copy, args.output / "freeze.txt"]
            )
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"captured {len(manifest['sha256'])} reference files in {args.output}")


if __name__ == "__main__":
    main()
