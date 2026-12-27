"""The model-facing public contract shared by the two Qwen3-TTS Base adapters."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import math
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import urlopen

FRAME_BLOCK = 16
CODEC_VOCAB = 3072
MAX_REFERENCE_BYTES = 10 * 1024 * 1024
SAMPLING = {"temperature": 0.9, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.05}
SUPPORTED_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
_REF_AUDIO_CACHE_MAX = 512
_REF_AUDIO_CACHE: OrderedDict[tuple[int, int, int, bytes], str] = OrderedDict()


def _text(value: object, name: str, limit: int, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or (not optional and not value.strip()):
        raise ValueError(f"{name} must be {'a string or null' if optional else 'nonempty text'}")
    if len(value) > limit:
        raise ValueError(f"{name} exceeds {limit} characters")
    return value if value.strip() else None


def _number(
    value: object, name: str, lower: float, upper: float, *, open_lower: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value > upper or (value <= lower if open_lower else value < lower):
        raise ValueError(f"{name} is outside its supported range")
    return float(value)


def _integer(value: object, name: str, lower: int, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer from {lower} to {upper}")
    return value


def reference_audio(value: object) -> str:
    """Resolve one reference once, validate its duration and return mono 24 kHz float WAV."""
    import numpy as np

    # Speech extras come from the adapter wheels; the native engine also works on its own.
    sf = import_module("soundfile")
    resample_poly = import_module("scipy.signal").resample_poly

    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if not isinstance(value, str) or not value:
        raise ValueError("Base requires one ref_audio clip")
    parsed = urlparse(value)
    cache_key: tuple[int, int, int, bytes] | None = None
    if parsed.scheme in ("http", "https"):
        with urlopen(value, timeout=30) as response:
            payload = response.read(MAX_REFERENCE_BYTES + 1)
    elif parsed.scheme == "file" or (not parsed.scheme and _is_file(value)):
        path = Path(unquote(parsed.path)) if parsed.scheme else Path(value)
        with path.open("rb") as source:
            payload = source.read(MAX_REFERENCE_BYTES + 1)
    else:
        cache_key = (
            id(sf.info),
            id(sf.read),
            len(value),
            hashlib.blake2b(value.encode("utf-8"), digest_size=16).digest(),
        )
        cached = _REF_AUDIO_CACHE.get(cache_key)
        if cached is not None:
            _REF_AUDIO_CACHE.move_to_end(cache_key)
            return cached
        encoded = value.partition(",")[2] if value.startswith("data:") else value
        try:
            payload = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError(
                "ref_audio must be a readable audio URL, file or base64 clip"
            ) from error
    if len(payload) > MAX_REFERENCE_BYTES:
        raise ValueError("ref_audio exceeds 10 MiB")
    try:
        metadata = sf.info(io.BytesIO(payload))
    except (sf.LibsndfileError, RuntimeError, ValueError) as error:
        raise ValueError("ref_audio must contain a readable audio clip") from error
    if metadata.samplerate <= 0 or metadata.frames <= 0:
        raise ValueError("ref_audio must contain frames at a positive sample rate")
    resampled = (metadata.frames * 24000 + metadata.samplerate - 1) // metadata.samplerate
    if not 5 <= resampled // 256 <= 2048:
        raise ValueError("ref_audio must contain 5 to 2048 mel frames after resampling")
    try:
        samples, rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, ValueError) as error:
        raise ValueError("ref_audio must contain a readable audio clip") from error
    samples = samples.mean(axis=1)
    if not np.isfinite(samples).all() or np.abs(samples).max() > 1:
        raise ValueError("ref_audio samples must be finite and in [-1, 1]")
    if rate != 24000:
        divisor = math.gcd(rate, 24000)
        samples = resample_poly(samples, 24000 // divisor, rate // divisor).astype(np.float32)
    if not np.isfinite(samples).all() or np.abs(samples).max() > 1:
        raise ValueError("ref_audio samples after resampling must be finite and in [-1, 1]")
    # FLOAT avoids another PCM rounding; both model workers read exactly these same samples.
    output = io.BytesIO()
    sf.write(output, samples, 24000, format="WAV", subtype="FLOAT")
    result = "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    if cache_key is not None:
        _REF_AUDIO_CACHE[cache_key] = result
        if len(_REF_AUDIO_CACHE) > _REF_AUDIO_CACHE_MAX:
            _REF_AUDIO_CACHE.popitem(last=False)
    return result


def _is_file(value: str) -> bool:
    try:
        return Path(value).is_file()
    except OSError:
        return False


def normalize(
    values: Mapping[str, Any],
    languages: Iterable[str],
    *,
    allow_streaming: bool = False,
) -> dict[str, Any]:
    """Validate the common Base fields without silently dropping requested model controls."""
    supported = {
        "model",
        "input",
        "voice",
        "speaker",
        "task_type",
        "ref_audio",
        "ref_text",
        "language",
        "instructions",
        "instruct",
        "x_vector_only_mode",
        "non_streaming_mode",
        "response_format",
        "temperature",
        "top_k",
        "top_p",
        "repetition_penalty",
        "max_new_tokens",
        "seed",
        "extra_params",
        "stream",
        "stream_format",
        "speed",
        "sample_rate",
        "initial_codec_chunk_frames",
        "word_timestamps",
        "ref_audio_2",
        "ambient_sound",
        "duration_seconds",
        "speaker_embedding",
    }
    unknown = set(values) - supported
    if unknown:
        raise ValueError(f"unsupported speech fields: {sorted(unknown)}")
    task = values.get("task_type") or "Base"
    voice = values.get("voice", values.get("speaker"))
    if isinstance(voice, dict):
        if "id" not in voice:
            raise ValueError("voice must name the Base voice")
        voice = voice.get("id")
    if task != "Base" or (voice is not None and str(voice).lower() not in ("base", "alloy", "")):
        raise ValueError(
            "Both integrations support only Base; CustomVoice and VoiceDesign are unsupported"
        )
    text = _text(values.get("input"), "input", 4096)
    transcript = _text(values.get("ref_text"), "ref_text", 4096, optional=True)
    instructions = values.get("instructions", values.get("instruct"))
    if (
        "instructions" in values
        and "instruct" in values
        and values["instructions"] != values["instruct"]
    ):
        raise ValueError("instructions and instruct disagree")
    instructions = _text(instructions, "instructions", 512, optional=True)
    mode = values.get("x_vector_only_mode")
    if mode is not None and not isinstance(mode, bool):
        raise ValueError("x_vector_only_mode must be a boolean or null")
    if mode is False and transcript is None:
        raise ValueError("in-context cloning requires nonempty ref_text")
    x_vector = transcript is None if mode is None else mode
    if x_vector:
        transcript = None
    non_streaming = values.get("non_streaming_mode")
    if non_streaming is not None and not isinstance(non_streaming, bool):
        raise ValueError("non_streaming_mode must be a boolean or null")
    language = values.get("language") or "Auto"
    choices = {str(item).lower(): str(item).title() for item in languages}
    choices["auto"] = "Auto"
    if not isinstance(language, str) or language.lower() not in choices:
        raise ValueError(f"unsupported language: {language}")
    # Non-streaming deployments return complete native-rate WAV; streaming deployments
    # (vLLM-Omni async_chunk) also accept stream=True and native-rate PCM int16 output.
    response_format = values.get("response_format", "wav")
    allowed_formats = ("wav", "pcm") if allow_streaming else ("wav",)
    if response_format not in allowed_formats:
        raise ValueError("the Base speech contract supports response_format='wav'")
    stream = values.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("stream must be a boolean")
    if stream and not allow_streaming:
        raise ValueError("unsupported Base speech option: stream")
    stream_format = values.get("stream_format")
    if stream_format is not None and (not allow_streaming or stream_format not in ("audio", "sse")):
        raise ValueError("unsupported Base speech option: stream_format")
    inactive = {
        "speed": 1.0,
        "sample_rate": 24000,
        "initial_codec_chunk_frames": None,
        "word_timestamps": False,
        "ref_audio_2": None,
        "ambient_sound": None,
        "duration_seconds": None,
        "speaker_embedding": None,
    }
    for name, default in inactive.items():
        if name in values and values[name] is not None and values[name] != default:
            raise ValueError(f"unsupported Base speech option: {name}")
    extra = values.get("extra_params") or {}
    if not isinstance(extra, dict) or set(extra) - set(SAMPLING):
        raise ValueError(
            "extra_params supports only temperature, top_k, top_p and repetition_penalty"
        )
    selected = dict(SAMPLING)
    for name in selected:
        direct = values.get(name)
        nested = extra.get(name)
        if direct is not None and nested is not None and direct != nested:
            raise ValueError(f"{name} disagrees with extra_params")
        selected[name] = (
            direct if direct is not None else nested if nested is not None else selected[name]
        )
    selected["temperature"] = _number(selected["temperature"], "temperature", 0, 2)
    selected["top_p"] = _number(selected["top_p"], "top_p", 0, 1, open_lower=True)
    selected["repetition_penalty"] = _number(
        selected["repetition_penalty"], "repetition_penalty", 0, 2, open_lower=True
    )
    top_k = _integer(selected["top_k"], "top_k", -1, CODEC_VOCAB)
    selected["top_k"] = -1 if top_k == 0 else top_k
    maximum = _integer(
        values["max_new_tokens"] if values.get("max_new_tokens") is not None else 512,
        "max_new_tokens",
        3,
        2048,
    )
    seed = values.get("seed")
    if seed is not None:
        seed = _integer(seed, "seed", -(2**63), 2**63 - 1)
    return {
        "model": values.get("model", "default"),
        "input": text,
        "voice": "Base",
        "task_type": "Base",
        "ref_audio": reference_audio(values.get("ref_audio")),
        "ref_text": transcript,
        "instructions": instructions,
        "language": choices[language.lower()],
        "x_vector_only_mode": x_vector,
        "non_streaming_mode": bool(non_streaming),
        "response_format": response_format,
        "max_new_tokens": maximum,
        "seed": seed,
        **selected,
    }
