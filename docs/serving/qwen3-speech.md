---
hide: [toc]
---

# Qwen3 speech

This guide contains the model-specific serving profiles for Qwen3-ASR transcription and Qwen3-TTS
Base speech generation through the engine, vLLM and SGLang. Like the [MiniMax H3 profile](minimax-h3.md),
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
The engine-level contract and pinned reference capture are documented in
`crates/furiosa-opt-engine/tests/reference/qwen3_asr/README.md`.

## Qwen3-TTS Base voice cloning

The `Qwen/Qwen3-TTS-12Hz-1.7B-Base` checkpoint turns text and a reference clip into speech.
The `/v1/audio/speech` endpoint accepts a Base voice clone with a base64 WAV `ref_audio` data URI,
then returns WAV audio. SGLang schedules one talker frame at a time; the plugin uses the engine's
Speaker and Vocoder and sends the final waveform as request metadata to its HTTP route. Both
adapters support an optional `ref_text` containing the reference clip's transcript: a nonempty
transcript adds the clip's codec frames and transcript rows to the talker prompt. The vocoder uses
those frames as context and excludes their samples from the response. Omitting `ref_text`, passing
`null`, or passing an empty/whitespace string preserves Base x-vector cloning from `ref_audio` alone.
SGLang accepts `ref_text` as a string or `null`; reference audio remains required in both modes.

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
that holds those rows and the completion budget. CustomVoice and VoiceDesign are not supported.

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
