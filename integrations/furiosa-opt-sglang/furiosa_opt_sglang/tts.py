"""Build Qwen3-TTS Base prompts and hold the device stages used by SGLang speech requests."""

from __future__ import annotations

import base64
import binascii
import io
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional
from transformers import AutoTokenizer

import furiosa_opt_engine as engine
from furiosa_opt_engine._speech_request import CODEC_VOCAB, FRAME_BLOCK

if TYPE_CHECKING:
    from transformers import PretrainedConfig


PAD = 2148
MEL_HOP = 256
MAX_MEL_FRAMES = 2048
CODEC_HOP = 1920


@dataclass(frozen=True, slots=True)
class Prompt:
    rows: engine.HbmTensor
    texts: list[engine.HbmTensor]
    reference: list[list[int]] = field(default_factory=list)


@dataclass(slots=True)
class RequestState:
    rows: engine.HbmTensor
    texts: list[engine.HbmTensor]
    generator: torch.Generator
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    max_frames: int
    reference: list[list[int]] = field(default_factory=list)
    computed: int = 0
    frames: list[list[int]] = field(default_factory=list)
    firsts: list[int] = field(default_factory=list)
    next_row: engine.HbmTensor | None = None
    finished: bool = False
    exhausted: bool = False


class Speech:
    """The Qwen3-TTS speaker, speech encoders and vocoder owned by one SGLang runner."""

    vocoder_weights: engine.Weights | None = None

    def __init__(
        self,
        speaker: engine.qwen3_tts.Speaker,
        vocoder: engine.Vocoder,
        vocoder_weights: engine.Weights | None,
        speaker_encoder: engine.qwen3_tts.SpeakerEncoder,
        config: PretrainedConfig,
        directory: str,
        device: engine.Device,
    ) -> None:
        self.speaker = speaker
        self.vocoder = vocoder
        self.vocoder_weights = vocoder_weights
        self.speaker_encoder = speaker_encoder
        self.config = config
        self.talker = config.talker_config
        self.device = device
        self.directory = directory
        self.speech_encoder: engine.qwen3_tts.SpeechEncoder | None = None
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory, trust_remote_code=True, use_fast=True
        )
        self.tokenizer.padding_side = "left"
        projected = speaker.text(
            [
                int(config.tts_bos_token_id),
                int(config.tts_eos_token_id),
                int(config.tts_pad_token_id),
            ]
        )
        self.bos, self.text_eos, self.pad = (projected[index : index + 1] for index in range(3))
        self.eos = int(self.talker.codec_eos_token_id)
        subtalker = getattr(config, "subtalker_sampling_params", None) or {}
        self.subtalker_temperature = float(subtalker.get("temperature", 0.9))
        self.subtalker_top_k = int(subtalker.get("top_k", 50))
        self.subtalker_top_p = float(subtalker.get("top_p", 1.0))
        if not isinstance(self.tokenizer.eos_token_id, int):
            raise ValueError("Qwen3-TTS tokenizer must define an EOS token")
        self.rate = int(getattr(config.speaker_encoder_config, "sample_rate", 24000))

    @classmethod
    def load(cls, decoder: Any, config: PretrainedConfig) -> Speech:
        """Load the checkpoint's speaker-adjacent TTS stages onto the decoder's device."""
        if getattr(config, "tts_model_type", "base") != "base":
            raise ValueError(
                "Qwen3-TTS supports only Base; CustomVoice and VoiceDesign are unsupported"
            )
        if decoder.weights is None:
            raise RuntimeError("Qwen3-TTS speaker weights are not loaded")
        speaker = engine.qwen3_tts.Speaker.from_loaded(decoder.model, decoder.weights)
        checkpoint = decoder.checkpoint.mapped()
        vocoder = engine.Vocoder(checkpoint, chips=speaker.chips, architecture="Qwen3TTSCode2Wav")
        vocoder_weights = vocoder.load(checkpoint, decoder.device)
        return cls(
            speaker,
            vocoder,
            vocoder_weights,
            engine.qwen3_tts.SpeakerEncoder(checkpoint, decoder.device),
            config,
            decoder.checkpoint.directory,
            decoder.device,
        )

    def build(self, info: dict[str, Any], token_count: int) -> Prompt:
        """Build a Base clone, adding codec context when the reference has a transcript."""
        if info.get("task_type", "Base") != "Base" or info.get("voice", "Base") != "Base":
            raise ValueError(
                "Qwen3-TTS supports only Base; CustomVoice and VoiceDesign are unsupported"
            )
        ref_text = info.get("ref_text")
        if ref_text is not None and not isinstance(ref_text, str):
            raise ValueError("ref_text must be a string or null")
        x_vector = info.get("x_vector_only_mode")
        if x_vector is not None and not isinstance(x_vector, bool):
            raise ValueError("x_vector_only_mode must be a boolean or null")
        if x_vector is False and (not isinstance(ref_text, str) or not ref_text.strip()):
            raise ValueError("in-context cloning requires nonempty ref_text")
        non_streaming = bool(info.get("non_streaming_mode", False))
        instruct = info.get("instruct")
        if instruct is not None and not isinstance(instruct, str):
            raise ValueError("instructions must be a string or null")
        text = info.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Qwen3-TTS requires nonempty text")
        encoded = self.tokenizer(_assistant_text(text))["input_ids"]
        heading = (
            self.tokenizer(_instruct_text(instruct))["input_ids"]
            if instruct and instruct.strip()
            else []
        )
        # The boundary tokens and body layout follow the Qwen3-TTS Base prompt contract.
        body = encoded[3:-5]
        reference_wave = _reference_wave(info.get("ref_audio"), self.rate)
        voice = self._voice(reference_wave)
        reference_ids: list[int] = []
        reference: list[list[int]] = []
        if x_vector is not True and isinstance(ref_text, str) and ref_text.strip():
            reference_ids = self.tokenizer(_reference_text(ref_text))["input_ids"][3:-2]
            if self.speech_encoder is None:
                self.speech_encoder = engine.qwen3_tts.SpeechEncoder(
                    engine.Checkpoint(self.directory), self.device
                )
            reference = self.speech_encoder.encode(reference_wave).tolist()
        language = info.get("language", "Auto")
        if not isinstance(language, str) or (
            language.lower() != "auto" and language.lower() not in self.talker.codec_language_id
        ):
            raise ValueError(f"unsupported language: {language}")
        language_id = (
            self.talker.codec_language_id.get(language.lower())
            if isinstance(language, str) and language.lower() != "auto"
            else None
        )
        prefill = (
            [
                int(self.talker.codec_nothink_id),
                int(self.talker.codec_think_bos_id),
                int(self.talker.codec_think_eos_id),
            ]
            if language_id is None
            else [
                int(self.talker.codec_think_id),
                int(self.talker.codec_think_bos_id),
                int(language_id),
                int(self.talker.codec_think_eos_id),
            ]
        )
        role_ids = [int(token) for token in encoded[:3]]
        projected = self.speaker.text([*heading, *role_ids, *reference_ids, *body])
        role_rows = projected[len(heading) : len(heading) + len(role_ids)]
        codec_prefill = self.speaker.codec([*prefill, PAD, int(self.talker.codec_bos_id)])
        codec_pad = codec_prefill[len(prefill) : len(prefill) + 1]
        codec_bos = codec_prefill[len(prefill) + 1 : len(prefill) + 2]
        pairs: list[tuple[engine.HbmTensor | None, engine.HbmTensor | None]] = [
            (projected[index : index + 1], None) for index in range(len(heading))
        ] + [(role_rows[index : index + 1], None) for index in range(role_rows.shape[0])]
        pairs.extend((self.pad, codec_prefill[index : index + 1]) for index in range(len(prefill)))
        pairs.extend(((self.pad, voice), (self.bos, codec_pad)))
        text_start = len(heading) + len(role_ids)
        text_count = len(reference_ids) + len(body)
        texts = [
            projected[text_start + index : text_start + index + 1] for index in range(text_count)
        ]
        texts.append(self.text_eos)
        if not texts:
            raise ValueError("Qwen3-TTS text must produce at least one tokenizer row")
        if reference:
            # Match vLLM-Omni's streaming ICL prompt: codec BOS, then each reference frame,
            # over the transcript and target text rows, followed by padding when text ends.
            count = len(reference) + 1
            if non_streaming:
                pairs.extend((row, codec_pad) for row in texts)
                pairs.append((self.pad, codec_bos))
                over = [self.pad] * count
            else:
                over = texts[:count] + [self.pad] * max(count - len(texts), 0)
                pairs.append((over[0], codec_bos))
            for start in range(0, len(reference), FRAME_BLOCK):
                block = self.speaker.frame_rows(
                    reference[start : start + FRAME_BLOCK],
                    over[start + 1 : start + FRAME_BLOCK + 1],
                )
                pairs.extend((block[index : index + 1], None) for index in range(block.shape[0]))
            texts = [] if non_streaming else texts[count:]
        elif non_streaming:
            pairs.extend((row, codec_pad) for row in texts)
            pairs.append((self.pad, codec_bos))
            texts = []
        else:
            pairs.append((texts.pop(0), codec_bos))
        rows = self.speaker.add(pairs)
        if rows.shape[0] > token_count:
            raise ValueError(
                f"Qwen3-TTS prompt has {rows.shape[0]} rows for {token_count} scheduled tokens"
            )
        if rows.shape[0] < token_count:
            padding = self.speaker.add(
                [(rows[index : index + 1], None) for index in range(rows.shape[0])]
                + [(self.pad, None)] * (token_count - rows.shape[0])
            )
            rows = padding
        return Prompt(rows, texts, reference)

    def next_rows(self, frames: list[list[int]], texts: list[engine.HbmTensor]) -> engine.HbmTensor:
        """The talker inputs after each frame, with the next text row or text padding."""
        selected = [
            texts[index] if index < len(texts) else self.pad for index in range(len(frames))
        ]
        return self.speaker.frame_rows(frames, selected)

    def pads(self, count: int) -> engine.HbmTensor:
        """Upload codec pad token IDs; the scheduled rows override their embeddings."""
        return engine.HostTensor.from_dlpack(torch.full((count,), PAD, dtype=torch.int32)).to_hbm(
            self.device
        )

    def audio(
        self, frames: list[list[int]], *, reference: list[list[int]] | None = None
    ) -> np.ndarray:
        """Decode with reference context and return only the generated waveform."""
        if not frames:
            return np.zeros(0, dtype=np.float32)
        context = reference or []
        if self.vocoder_weights is not None:
            wave = self.vocoder.decode(self.vocoder_weights, [*context, *frames])
        else:
            wave = self.vocoder.decode([*context, *frames])  # type: ignore[call-arg]
        return wave[len(context) * self.vocoder.samples :].copy() if context else wave

    def _voice(self, wave: np.ndarray) -> engine.HbmTensor:
        audio = torch.from_numpy(wave).unsqueeze(0)
        mels = _mel_spectrogram(audio, self.rate).transpose(1, 2)[0].contiguous().numpy()
        return self.speaker_encoder.embed(mels)

    def state(
        self,
        info: dict[str, Any],
        token_count: int,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        max_frames: int,
        seed: int | None,
    ) -> RequestState:
        prompt = self.build(info, token_count)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed if seed is not None else torch.seed())
        return RequestState(
            prompt.rows,
            prompt.texts,
            generator,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            max_frames,
            reference=prompt.reference,
        )

    def first_row(self, scores: np.ndarray, state: RequestState) -> int:
        """Draw one frame's first code from this request's parameters and history."""
        # Match the Omni sampler's live vocabulary so padded zero-probability entries do not
        # consume a different RNG sequence under the same public request seed.
        row = torch.from_numpy(np.asarray(scores)[:CODEC_VOCAB]).to(torch.float64)
        if len(state.frames) < 2:
            row[self.eos] = float("-inf")
        if state.repetition_penalty != 1 and state.firsts:
            seen = torch.tensor(sorted(set(state.firsts)), dtype=torch.long)
            values = row[seen]
            row[seen] = torch.where(
                values > 0,
                values / state.repetition_penalty,
                values * state.repetition_penalty,
            )
        if state.temperature <= 0:
            return int(torch.argmax(row))
        row /= state.temperature
        if 0 < state.top_k < row.numel():
            threshold = torch.topk(row, state.top_k).values[-1]
            row.masked_fill_(row < threshold, float("-inf"))
        probabilities = torch.softmax(row, dim=-1)
        if state.top_p < 1:
            ordered, order = torch.sort(probabilities, descending=True)
            probabilities[order[ordered.cumsum(0) - ordered >= state.top_p]] = 0
        return int(torch.multinomial(probabilities, 1, generator=state.generator))

    @staticmethod
    def seed(state: RequestState) -> int:
        """Draw a deterministic predictor seed from this request's independent generator."""
        return int(torch.randint(0, 2**63 - 1, (), generator=state.generator))

    def accept_frame(self, state: RequestState, first: int, frame: list[int]) -> None:
        """Record a sampled frame and prepare its next talker input when generation continues."""
        state.firsts.append(first)
        state.frames.append(frame)
        state.exhausted = len(state.frames) >= state.max_frames
        state.finished = state.exhausted
        if not state.finished:
            next_row = self.next_rows([frame], state.texts)
            state.next_row = next_row[:1]
            if state.texts:
                state.texts.pop(0)


def _assistant_text(text: str) -> str:
    return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"


def _reference_text(text: str) -> str:
    return f"<|im_start|>assistant\n{text}<|im_end|>\n"


def _instruct_text(text: str) -> str:
    return f"<|im_start|>user\n{text}<|im_end|>\n"


def reference_frame_count(value: object, rate: int) -> int:
    """Count the codec rows the worker will add before native token admission."""
    samples = _reference_wave(value, rate)
    return (len(samples) + CODEC_HOP - 1) // CODEC_HOP


def _reference_wave(value: object, rate: int) -> np.ndarray:
    if not isinstance(value, str) or not value:
        raise ValueError("Qwen3-TTS Base requires ref_audio as a base64 WAV data URI")
    encoded = value.partition(",")[2] if value.startswith("data:") else value
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("ref_audio must contain valid base64 WAV data") from error
    try:
        metadata = sf.info(io.BytesIO(payload))
    except Exception as error:
        raise ValueError("ref_audio must contain a readable base64 WAV clip") from error
    if metadata.frames <= 0 or metadata.samplerate <= 0:
        raise ValueError("ref_audio must contain audio frames at a positive sample rate")
    resampled = (metadata.frames * rate + metadata.samplerate - 1) // metadata.samplerate
    mel_frames = resampled // MEL_HOP
    if not 5 <= mel_frames <= MAX_MEL_FRAMES:
        raise ValueError("ref_audio must contain 5 to 2048 mel frames after resampling")
    try:
        wave, source_rate = sf.read(io.BytesIO(payload), dtype="float32")
    except Exception as error:
        raise ValueError("ref_audio must contain a readable base64 WAV clip") from error
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if wave.ndim != 1 or not wave.size:
        raise ValueError("ref_audio must contain mono audio samples")
    if source_rate != rate:
        samples = torchaudio.functional.resample(torch.from_numpy(wave), source_rate, rate)
        wave = samples.numpy()
    return np.ascontiguousarray(wave, dtype=np.float32)


@lru_cache(maxsize=4)
def _mel_basis(rate: int) -> torch.Tensor:
    from torchaudio.functional import melscale_fbanks

    return melscale_fbanks(
        n_freqs=513,
        f_min=0.0,
        f_max=rate / 2,
        n_mels=128,
        sample_rate=rate,
        norm="slaney",
        mel_scale="slaney",
    ).T.contiguous()


def _mel_spectrogram(wave: torch.Tensor, rate: int) -> torch.Tensor:
    n_fft, hop, window = 1024, 256, 1024
    padding = (n_fft - hop) // 2
    wave = torch.nn.functional.pad(wave.unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
    spectrum = torch.stft(
        wave,
        n_fft,
        hop_length=hop,
        win_length=window,
        window=torch.hann_window(window),
        center=False,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    magnitude = torch.sqrt(torch.view_as_real(spectrum).pow(2).sum(-1) + 1e-9)
    return torch.log(torch.clamp(_mel_basis(rate) @ magnitude, min=1e-5))
