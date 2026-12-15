---
hide: [toc]
---

# Qwen3 speech

This page separates the lower-level Qwen3-ASR engine path from the Qwen3-TTS vLLM-Omni server.
The generic [vLLM and SGLang serving table](index.md#feature-support) covers decoder and pooling
features; these speech paths do not add audio serving to SGLang.

## Qwen3-ASR through the engine

The engine loads the pinned `Qwen/Qwen3-ASR-1.7B-hf` audio tower and text decoder. A caller supplies
the processor's mel features and prompt, embeds the audio with the engine's encoder, and replaces
the prompt's `<|audio_pad|>` rows before greedy text decoding. The engine API provides these model
parts; the vLLM and SGLang plugins do not expose a turnkey `/v1/audio/transcriptions` endpoint for
this checkpoint.

The Rust integration test `crates/furiosa-opt-engine/tests/qwen3_asr.rs` shows the full sequence.
Its pinned audio, checkpoint revision and reference-generation command are in
`crates/furiosa-opt-engine/tests/reference/qwen3_asr/README.md`.

## Qwen3-TTS through vLLM-Omni

The validated `Qwen/Qwen3-TTS-12Hz-1.7B-Base` profile uses two vLLM-Omni stages: the talker
generates codec frames, and the code2wav stage turns those frames into audio. The stages use two
RNGD chips and pass the complete frame payload through shared memory.

Install the vLLM plugin with its `omni` extra as described in
[Installation](../getting-started/installation.md). From the repository root, start the profile
with two free chips:

```bash
FURIOSA_VISIBLE_CHIPS=0,1 vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --omni --trust-remote-code \
  --deploy-config integrations/furiosa-opt-vllm/furiosa_opt_vllm/omni/qwen3_tts.yaml
```

The deploy file sets `devices: "0"` and `devices: "1"` for the two stages; these are indices in
`FURIOSA_VISIBLE_CHIPS`. It also disables asynchronous chunking and sets the talker and decoder
sampling defaults. The plugin's `omni/talker.py` and `omni/code2wav.py` workers call the engine for
speech encoding, speaker embedding, talker decoding and waveform synthesis.

This Qwen3-TTS profile is specific to vLLM-Omni. The generic vLLM option page covers ordinary
decoder and pooling servers; [SGLang speculative decoding](sglang.md#speculative-decoding) applies to
text draft models and does not serve Qwen3 speech.
