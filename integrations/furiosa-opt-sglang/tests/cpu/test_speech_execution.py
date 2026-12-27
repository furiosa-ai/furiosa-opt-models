"""Exercise the speech endpoint, native admission and generation with host device stand-ins."""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from sglang.srt.managers import tokenizer_manager as native
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams

import furiosa_opt_engine as engine
from furiosa_opt_sglang.generation.speech import issue
from furiosa_opt_sglang.request import validate_request
from furiosa_opt_sglang.serving import SpeechRequest, speech
from furiosa_opt_sglang.tts import PAD, Speech

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("ref_text", [None, "", "   ", "reference words"])
@pytest.mark.parametrize("exhausted", [False, True])
def test_speech_endpoint_runs_prefill_decode_and_codec_eos(
    monkeypatch: pytest.MonkeyPatch, ref_text: str | None, exhausted: bool
) -> None:
    """Only device transfers/forwards are replaced; the endpoint and speech worker run normally."""
    uploads: list[torch.Tensor] = []
    calls: list[Any] = []

    class Host:
        def __init__(self, value: torch.Tensor) -> None:
            self.value = value

        @staticmethod
        def from_dlpack(value: torch.Tensor) -> Host:
            return Host(value)

        def to_hbm(self, device: object) -> torch.Tensor:
            uploads.append(self.value.clone())
            return self.value

    def request(
        blocks: list[list[int]],
        cached: int,
        tokens: torch.Tensor,
        keep: object,
        *,
        overrides: list[tuple[int, torch.Tensor]],
    ) -> SimpleNamespace:
        assert tokens.dtype == torch.int32 and tokens.ndim == 1
        assert tokens.tolist() == [PAD] * len(tokens)
        assert overrides[0][0] == 0 and len(overrides[0][1]) == len(tokens)
        return SimpleNamespace(blocks=blocks, cached=cached, tokens=tokens, keep=keep)

    class Speaker:
        @staticmethod
        def text(ids: list[int]) -> torch.Tensor:
            return torch.ones(len(ids), 2)

        codec = text

        @staticmethod
        def add(pairs: list[tuple[torch.Tensor | None, torch.Tensor | None]]) -> torch.Tensor:
            return torch.cat([sum(row for row in pair if row is not None) for pair in pairs])

        def forward(self, requests: list[Any], storage: object) -> tuple[SimpleNamespace, object]:
            calls.extend(requests)
            scores = np.zeros((len(requests), 8), dtype=np.float32)
            scores[:, 3 if len(calls) == 3 and not exhausted else 0] = 10
            return SimpleNamespace(to_host=lambda: SimpleNamespace(numpy=lambda: scores)), object()

        @staticmethod
        def frames(
            prepared: object, firsts: list[int], seeds: list[int], **kwargs: object
        ) -> torch.Tensor:
            assert prepared is not None
            return torch.tensor([[first] * 16 for first in firsts])

        @staticmethod
        def frame_rows(frames: list[list[int]], texts: list[torch.Tensor]) -> torch.Tensor:
            return torch.cat(texts)

    class Tokenizer:
        eos_token_id = 151645

        def __call__(self, text: str) -> dict[str, list[int]]:
            return {"input_ids": list(range(1, 11))}

    monkeypatch.setattr(engine, "HostTensor", Host)
    monkeypatch.setattr(engine.decoder, "Request", request)
    monkeypatch.setattr(
        native,
        "get_exec",
        lambda: SimpleNamespace(features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)),
    )
    monkeypatch.setattr(
        native, "get_server_return_hidden_states_mode", lambda: CaptureHiddenMode.NULL
    )
    model = Speech.__new__(Speech)
    model.device, model.speaker, model.tokenizer = object(), Speaker(), Tokenizer()
    model.pad = model.bos = model.text_eos = torch.ones(1, 2)
    model.talker = SimpleNamespace(
        codec_language_id={},
        codec_nothink_id=1,
        codec_think_bos_id=2,
        codec_think_eos_id=3,
        codec_bos_id=4,
    )
    model.eos, model.rate = 3, 24000
    model.subtalker_temperature, model.subtalker_top_k, model.subtalker_top_p = 0.9, 50, 1.0
    model.speaker_encoder = SimpleNamespace(embed=lambda mels: torch.ones(1, 2))
    reference_calls: list[np.ndarray] = []
    decoded: list[list[list[int]]] = []

    def codes(samples: np.ndarray) -> np.ndarray:
        reference_calls.append(samples)
        return np.full(((len(samples) + 1919) // 1920, 16), 7, dtype=np.int32)

    def decode(frames: list[list[int]]) -> np.ndarray:
        decoded.append(frames)
        return np.full(len(frames) * 2, 0.25, np.float32)

    model.speech_encoder = SimpleNamespace(encode=codes)
    model.vocoder = SimpleNamespace(decode=decode, samples=2)
    model.vocoder_weights = None
    manager = native.TokenizerManager.__new__(native.TokenizerManager)
    manager.model_config = SimpleNamespace(
        vocab_size=3072,
        joint_head_config=None,
        hf_config=SimpleNamespace(
            architectures=["Qwen3TTSForConditionalGeneration"],
            talker_config=model.talker,
            eos_token_id=None,
        ),
    )
    manager.tokenizer, manager.preferred_sampling_params = model.tokenizer, None
    manager.context_len, manager.num_reserved_tokens = 1024, 0
    manager.allow_auto_truncate, manager.validate_total_tokens = False, True
    runner = SimpleNamespace(
        speech=model,
        speech_requests={},
        req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(1024).reshape(1, -1)),
        model=SimpleNamespace(
            loaded=SimpleNamespace(
                cache=SimpleNamespace(storage=object()),
                core=SimpleNamespace(model=model.speaker, pool=SimpleNamespace(block=16), rows=64),
            )
        ),
    )

    async def generate(obj: GenerateReqInput, raw: object):
        validate_request(manager, obj, obj.input_ids)
        native.TokenizerManager._validate_one_request(manager, obj, obj.input_ids)
        params = SamplingParams(**obj.sampling_params)
        req = SimpleNamespace(
            sampling_params=params,
            origin_input_ids=obj.input_ids,
            full_untruncated_fill_ids=list(obj.input_ids),
        )
        batch = SimpleNamespace(
            reqs=[req],
            req_pool_indices=torch.tensor([0]),
            input_ids=torch.tensor(obj.input_ids),
            seq_lens=torch.tensor([len(obj.input_ids)]),
            extend_lens=[len(obj.input_ids)],
            encoder_lens_cpu=None,
            return_logprob=False,
            extend_logprob_start_lens=[0],
            top_logprobs_nums=None,
            token_ids_logprobs=None,
            forward_mode=ForwardMode.EXTEND,
        )
        for _ in range(3):
            result = issue(runner, batch)
            token = result.next_token_ids.item()
            if token == model.tokenizer.eos_token_id:
                yield {"meta_info": result.logits_output.customized_info}
                return
            req.full_untruncated_fill_ids.append(token)
            batch.forward_mode, batch.input_ids = ForwardMode.DECODE, torch.tensor([token])
            batch.seq_lens += 1
        raise AssertionError("the codec EOS did not complete the speech request")

    manager.generate_request = generate
    raw = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                openai_serving_completion=SimpleNamespace(tokenizer_manager=manager)
            )
        )
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(24000)
        clip.writeframes(bytes(48000))
    reference = "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()
    submitted = SpeechRequest(
        input="hello",
        ref_audio=reference,
        ref_text=ref_text,
        temperature=0,
        top_k=0,
        repetition_penalty=1,
        max_new_tokens=3 if exhausted else 512,
    )
    if exhausted:
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as error:
            asyncio.run(speech(submitted, raw))
        assert error.value.status_code == 503 and "without EOS" in error.value.detail
        assert decoded == [], "a length-limited request must not return partial audio"
        return
    response = asyncio.run(speech(submitted, raw))
    assert response.media_type == "audio/wav" and response.body[:4] == b"RIFF"
    context_frames = 13 if ref_text and ref_text.strip() else 0
    prompt_rows = 9 + context_frames
    assert [call.cached for call in calls] == [0, prompt_rows, prompt_rows + 1]
    assert [len(value) for value in uploads] == [prompt_rows, 1, 1]
    assert len(runner.speech_requests[0].frames) == 2
    assert len(runner.speech_requests[0].reference) == context_frames
    assert len(reference_calls) == int(context_frames != 0)
    assert len(decoded[0]) == context_frames + 2
    assert all(frame == [7] * 16 for frame in decoded[0][:context_frames])
    with wave.open(io.BytesIO(response.body), "rb") as wav:
        assert wav.getnframes() == 4, "reference context samples are excluded from the response"
