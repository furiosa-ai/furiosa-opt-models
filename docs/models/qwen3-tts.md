---
hide: [toc]
---

# Qwen3-TTS 12Hz 1.7B Base

Speech generation · Weights BF16 · Activations BF16
{: .facts }

[`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (pinned
revision `fd4b254389122332181a7c3db7f27e918eec64e3` in [inventory.json](inventory.json)) runs
zero-shot Base voice cloning on RNGD across four on-device stages: the 1.7B talker and 15-step
code predictor (`Qwen3TTSTalkerForConditionalGeneration`), the 12 Hz speech decoder
(`Qwen3TTSCode2Wav`), the ECAPA-TDNN speaker encoder, and the 12 Hz Mimi speech tokenizer.

Only Base voice cloning (x-vector and in-context) is supported; CustomVoice and VoiceDesign
requests are refused. See the [Qwen3 speech guide](../serving/qwen3-speech.md#qwen3-tts-base-voice-cloning)
for the `/v1/audio/speech` contract and [Environment variables](../reference/environment.md#qwen3-tts)
for 4-PE half-chip runtime settings.

=== "vLLM (4-PE fused)"

    ```bash
    FURIOSA_VISIBLE_CHIPS=0 FURIOSA_PE_RANGE=0..4 \
      vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-Base --omni --trust-remote-code \
      --deploy-config integrations/furiosa-opt-vllm/furiosa_opt_vllm/omni/qwen3_tts_pe4_stream.yaml
    ```

=== "vLLM (8-PE two-stage)"

    ```bash
    FURIOSA_VISIBLE_CHIPS=0,1 \
      vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-Base --omni --trust-remote-code \
      --deploy-config integrations/furiosa-opt-vllm/furiosa_opt_vllm/omni/qwen3_tts.yaml
    ```

=== "SGLang"

    ```bash
    python -m sglang.launch_server \
      --model-path Qwen/Qwen3-TTS-12Hz-1.7B-Base --trust-remote-code
    ```
