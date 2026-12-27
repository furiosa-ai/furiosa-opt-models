---
hide: [toc]
---

# Qwen3 speech

This guide contains the model-specific serving profiles for Qwen3-ASR transcription and Qwen3-TTS
Base speech generation through the engine, vLLM and SGLang. Like the [MiniMax H3 profile](diffusion.md#example-minimax-h3-fl2va),
it documents model routes and constraints that do not fit the generic decoder and pooling API
matrix. The [serving overview](index.md#feature-support) lists speech as a capability and links here
for the Qwen3 models that provide it.

## Qwen3-ASR transcription

The `Qwen/Qwen3-ASR-1.7B-hf` checkpoint accepts audio and returns a transcript through
`/v1/audio/transcriptions` in both serving plugins. SGLang's multimodal processor extracts the
audio features; the Furiosa worker runs the checkpoint's audio tower on RNGD and replaces the
scheduled audio-placeholder rows before greedy decoding. The plugin maps SGLang's near-greedy
ASR setting to top-1 decoding because engine calls return token IDs rather than scores.

Install the [SGLang plugin](../getting-started/installation.md#sglang), then start the server:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-ASR-1.7B-hf --trust-remote-code
```

Send an audio file with the OpenAI-compatible transcription endpoint:

```bash
curl http://127.0.0.1:30000/v1/audio/transcriptions \
  -F file=@speech.wav -F model=Qwen/Qwen3-ASR-1.7B-hf -F response_format=json
```

The vLLM plugin exposes the same transcription route. Start its server:

```bash
vllm serve Qwen/Qwen3-ASR-1.7B-hf --trust-remote-code
```

Then send the same multipart request to `http://127.0.0.1:8000/v1/audio/transcriptions`.
By default, single-chip `vllm serve Qwen/Qwen3-ASR-1.7B-hf` runs on the 8-PE fused `FastAsr`
engine (`max_model_len <= 1024`, `max_num_seqs <= 64`, prefix caching off, zero-GIL
`RustMelExtractor` mel frontend). Set `FURIOSA_FAST_ASR=0` or pass `--max-model-len` above
`1024` (or incompatible options such as LoRA, sleep mode, or tensor parallelism) to fall back to
the paged generic decoder.

For two-chip RNGD deployments, start one `vllm serve` worker per chip using the profiles under
`integrations/furiosa-opt-vllm/furiosa_opt_vllm/omni/deploy/` (`qwen3_asr_streaming.yaml` with
`--max-num-seqs 16 --max-num-batched-tokens 384`, or `qwen3_asr_throughput.yaml` with
`--max-num-seqs 64 --max-num-batched-tokens 704`) and front them with the least-in-flight async
router:

```bash
python -m furiosa_opt_vllm.omni.asr_router \
  --host 127.0.0.1 --port 8103 \
  --workers http://127.0.0.1:8201,http://127.0.0.1:8202
```

The engine-level contract and pinned reference capture are documented in
`crates/furiosa-opt-engine/tests/reference/qwen3_asr/README.md`.

## Qwen3-TTS Base voice cloning

Both integrations support only `Qwen/Qwen3-TTS-12Hz-1.7B-Base`; neither supports CustomVoice or
VoiceDesign.

The `Qwen/Qwen3-TTS-12Hz-1.7B-Base` checkpoint turns text and a reference clip into speech.
The `/v1/audio/speech` endpoint accepts a Base voice clone with a base64 WAV `ref_audio` data URI,
then returns WAV audio. SGLang schedules one talker frame at a time; the plugin uses the engine's
Speaker and Vocoder and sends the final waveform as request metadata to its HTTP route. Both
adapters apply the same public Base request contract:

| Field | Shared behavior |
| --- | --- |
| `voice` / `task_type` | Base only. Omitted voice, `Base`, and the OpenAI default `alloy` select the reference voice. Named/precomputed voices, CustomVoice and VoiceDesign are refused. |
| `ref_audio` | One base64 clip or data URI (remote URLs and local file paths are refused); at most 10 MiB. Audio is decoded, mixed to mono and resampled to 24 kHz before either model worker reads it. The reference must yield 5–2048 mel frames (up to about 21.8 s). |
| `ref_text` / `x_vector_only_mode` | Omitted/null/blank transcript automatically selects x-vector cloning. A nonempty transcript selects in-context cloning. Explicit `true` selects x-vector; explicit `false` requires a nonempty transcript. |
| `instructions` (alias `instruct`) | Optional style/emotion text, up to 512 characters, projected before the Base prompt. |
| `language` | `Auto` or a language in the checkpoint's codec-language map, case-insensitive; unknown languages are refused. |
| Sampling | Defaults: temperature 0.9, top-k 50, top-p 1.0 and repetition penalty 1.05. These fields work directly or in `extra_params`; conflicting/unsupported controls are refused. Top-k 0/-1 disables the filter. Temperature is 0–2, top-p is (0,1], repetition penalty is (0,2]. |
| `seed` / budget | Optional signed 64-bit seed. `max_new_tokens` defaults to 512 and accepts 3–2048 tokens including codec EOS. Exhausting the budget without EOS is an error rather than a partial successful waveform. |
| Output / transport | Complete mono 24 kHz WAV. HTTP streaming, output transcoding, speed changes and word timestamps are outside this shared deployment contract and are refused. |

In-context cloning adds the reference codec frames and transcript rows to the talker prompt. The
vocoder uses those frames as context and excludes their samples from the response. `non_streaming_mode`
optionally places the complete text in the prompt; it controls the model prompt and does not enable
HTTP streaming. Input text and reference transcript are each limited to 4096 characters. Reference
audio is required in both cloning modes.

Install the [SGLang plugin](../getting-started/installation.md#sglang) and start the server:

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-Base --trust-remote-code
```

Create `reference.wav` with mono 24 kHz audio and call the speech endpoint:

```bash
ref_audio="data:audio/wav;base64,$(base64 -w0 reference.wav)"
curl http://127.0.0.1:30000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Qwen/Qwen3-TTS-12Hz-1.7B-Base\",\"input\":\"Hello there.\",\"voice\":\"Base\",\"ref_audio\":\"$ref_audio\",\"response_format\":\"wav\"}" \
  --output speech.wav
```

SGLang disables prefix reuse and prefill chunking for these requests because prompt rows depend on
the reference voice. Its generated audio is returned only when the request completes. To use
in-context cloning, add `"ref_text":"Reference transcript."` to the same request. The server
reserves the reference's codec rows before native context-length admission; choose a context length
that holds instruction/reference rows and the completion budget. Both routes refuse unsupported
task types instead of treating CustomVoice or VoiceDesign requests as Base.

### Qwen3-TTS on vLLM-Omni

The vLLM-Omni profile uses separate talker and code2wav stages on two RNGD chips:

```bash
FURIOSA_VISIBLE_CHIPS=0,1 vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --omni --trust-remote-code \
  --deploy-config integrations/furiosa-opt-vllm/furiosa_opt_vllm/omni/qwen3_tts.yaml
```

The deploy file selects the two visible chips, disables asynchronous chunking and sets the talker
and decoder sampling defaults. Its request path supports reference-text codec context in addition
to the speaker embedding. `crates/furiosa-opt-engine/tests/reference/qwen3_tts/README.md` documents
the pinned checkpoint and Rust device-test assets.

For example, supply reference audio and its transcript as a data URI:

```bash
ref_audio="data:audio/wav;base64,$(base64 -w0 reference.wav)"
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"Qwen/Qwen3-TTS-12Hz-1.7B-Base\",\"input\":\"Hello there.\",\"task_type\":\"Base\",\"ref_audio\":\"$ref_audio\",\"ref_text\":\"Reference transcript.\",\"response_format\":\"wav\"}" \
  --output speech.wav
```
