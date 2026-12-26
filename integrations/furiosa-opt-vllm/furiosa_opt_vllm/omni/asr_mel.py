"""Fast bit-exact Whisper 128-mel extractor, audio decoder, and Qwen3-ASR prompt builder."""

from __future__ import annotations

import io
import re
import struct
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

AUDIO_PAD_TOKEN_ID = 151676
EOS_TOKEN_IDS = frozenset((151643, 151645))
ASR_TEXT_TAG = "<asr_text>"
_CHATML_LIKE = re.compile(r"<\|[^|]+\|>")

# Official Qwen3-ASR language code -> canonical language name mapping (matches vLLM qwen3_asr.py)
SUPPORTED_LANGUAGES: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}


def audio_rows_for_frames(frames: int) -> int:
    """Exact Qwen3-ASR conv frontend output token count for `frames` mel frames."""
    if frames <= 0:
        return 0
    full, rem = divmod(frames, 100)
    if rem == 0:
        return full * 13
    h1 = (rem - 1) // 2 + 1
    h2 = (h1 - 1) // 2 + 1
    h3 = (h2 - 1) // 2 + 1
    return full * 13 + h3


def decode_audio_16k(raw_bytes: bytes) -> tuple[np.ndarray, float]:
    """Decode WAV/FLAC/audio bytes into mono float32 at 16 kHz plus duration in seconds.

    Fast-paths standard PCM16 16 kHz mono WAV (sent by `vllm bench serve --backend openai-audio`
    and `wer_eval_rngd.py`) in ~15 us without opening libsndfile.
    """
    if len(raw_bytes) >= 44 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        pos = 12
        fmt_ok = False
        n_channels = 0
        sample_rate = 0
        bits_per_sample = 0
        n = len(raw_bytes)
        while pos + 8 <= n:
            chunk_id = raw_bytes[pos : pos + 4]
            chunk_size = struct.unpack_from("<I", raw_bytes, pos + 4)[0]
            data_start = pos + 8
            data_end = data_start + chunk_size
            if chunk_id == b"fmt " and chunk_size >= 16 and data_end <= n:
                audio_fmt, n_channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                    "<HHIIHH", raw_bytes, data_start
                )
                fmt_ok = audio_fmt == 1 and bits_per_sample == 16 and n_channels in (1, 2)
            elif chunk_id == b"data" and fmt_ok and sample_rate == 16000 and data_end <= n:
                usable = (chunk_size // (2 * n_channels)) * (2 * n_channels)
                pcm = np.frombuffer(raw_bytes, dtype="<i2", count=usable // 2, offset=data_start)
                if n_channels == 2:
                    arr = pcm.reshape(-1, 2).mean(axis=1, dtype=np.float32) * (1.0 / 32768.0)
                else:
                    arr = pcm.astype(np.float32) * (1.0 / 32768.0)
                return arr, float(arr.shape[0]) / 16000.0
            pos = data_end + (chunk_size & 1)

    import soundfile as sf

    arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if arr.ndim > 1:
        arr = arr.mean(axis=1, dtype=np.float32)
    dur = float(arr.shape[0]) / float(sr)
    if sr != 16000:
        import librosa

        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000).astype(np.float32, copy=False)
    return np.ascontiguousarray(arr, dtype=np.float32), dur


class WhisperMelExtractor:
    """Bit-exact PyTorch STFT implementation of HuggingFace `WhisperFeatureExtractor`."""

    def __init__(self, model_path: str | Path) -> None:
        self.processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        fe = self.processor.feature_extractor
        self.n_fft: int = int(fe.n_fft)
        self.hop_length: int = int(fe.hop_length)
        self.mel_filters_t = torch.from_numpy(fe.mel_filters.T.astype(np.float32)).contiguous()
        self.hann_window = torch.hann_window(self.n_fft, dtype=torch.float32)
        self._prompt_cache: dict[tuple[str | None, str], tuple[list[int], list[int]]] = {}

    def extract_bf16_u16(self, wav_f32: np.ndarray) -> tuple[np.ndarray, int]:
        """Return contiguous `[T, 128]` BF16 raw `uint16` mel frames and frame count `T`."""
        wav = torch.from_numpy(np.ascontiguousarray(wav_f32, dtype=np.float32))
        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.hann_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        magnitudes = stft[..., :-1].abs().pow(2)
        mel_spec = self.mel_filters_t @ magnitudes  # [128, T]
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) * 0.25
        frames_t = log_spec.transpose(0, 1).to(torch.bfloat16).contiguous()  # [T, 128]
        return frames_t.view(torch.uint16).numpy(), int(frames_t.shape[0])

    def prompt_parts(
        self,
        language: str | None = "en",
        request_prompt: str | None = None,
    ) -> tuple[list[int], list[int]]:
        """Return `(prefix_token_ids, suffix_token_ids)` around `<|audio_pad|>`."""
        ctx = _CHATML_LIKE.sub("", request_prompt).strip() if request_prompt else ""
        key = (language, ctx)
        cached = self._prompt_cache.get(key)
        if cached is not None:
            return cached

        sys_turn = f"<|im_start|>system\n{ctx}<|im_end|>\n" if ctx else ""
        prompt = (
            f"{sys_turn}"
            f"<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        if language is not None and language != "":
            full_lang = SUPPORTED_LANGUAGES.get(language, language)
            prompt += f"language {full_lang}{ASR_TEXT_TAG}"

        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        pad_idx = ids.index(AUDIO_PAD_TOKEN_ID)
        parts = (ids[:pad_idx], ids[pad_idx + 1 :])
        if len(self._prompt_cache) < 256:
            self._prompt_cache[key] = parts
        return parts

    def decode_tokens(self, token_ids: list[int]) -> str:
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        if ASR_TEXT_TAG in text:
            _, text = text.rsplit(ASR_TEXT_TAG, 1)
        return text


def strip_asr_prefix(text: str) -> str:
    if ASR_TEXT_TAG in text:
        _, text = text.rsplit(ASR_TEXT_TAG, 1)
    return text
