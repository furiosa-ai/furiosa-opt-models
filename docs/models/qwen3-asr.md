---
hide: [toc]
---

# Qwen3-ASR 1.7B

Speech recognition · Weights BF16 · Activations BF16
{: .facts }

[`Qwen/Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) (pinned revision
`bcd2b5b7f32b480ab5790554cfa8347f246a14f3` in [inventory.json](inventory.json)) runs automatic
speech recognition on RNGD across two on-device stages: the 128-mel Whisper-style convolutional
and transformer audio tower (`FastAsrEncoder`) and the 28-layer 1.7B text decoder with fused
151,936-vocabulary greedy argmax (`FastAsrDecoderEngine`).

In single-chip vLLM serving, eligible requests run by default on the 8-PE fused `FastAsr` path
(`max_model_len <= 1024`, `max_num_seqs <= 64`, prefix caching off, zero-GIL `RustMelExtractor`
frontend, zero-host-roundtrip audio embedding splicing, and fused `FastAsrMixedLaunch` chunked
prefill + active decode). Set `FURIOSA_FAST_ASR=0` or pass `--max-model-len` above `1024` to fall
back to the paged generic decoder. See the
[Qwen3 speech guide](../serving/qwen3-speech.md#qwen3-asr-transcription) for the
`/v1/audio/transcriptions` contract and
[Environment variables](../reference/environment.md#qwen3-asr) for runtime settings.

=== "vLLM (single-chip FastAsr)"

    ```bash
    FURIOSA_VISIBLE_CHIPS=0 \
      vllm serve Qwen/Qwen3-ASR-1.7B-hf --trust-remote-code
    ```

=== "vLLM (2-chip streaming / throughput)"

    ```bash
    # Start one 8-PE FastAsr worker per chip (streaming: --max-num-seqs 16 --max-num-batched-tokens 384;
    # throughput: --max-num-seqs 64 --max-num-batched-tokens 704) using the deploy profiles in
    # integrations/furiosa-opt-vllm/furiosa_opt_vllm/omni/deploy/.
    FURIOSA_VISIBLE_CHIPS=0 vllm serve Qwen/Qwen3-ASR-1.7B-hf --trust-remote-code \
      --port 8201 --max-model-len 1024 --max-num-seqs 64 --max-num-batched-tokens 704 \
      --no-enable-prefix-caching &
    FURIOSA_VISIBLE_CHIPS=1 vllm serve Qwen/Qwen3-ASR-1.7B-hf --trust-remote-code \
      --port 8202 --max-model-len 1024 --max-num-seqs 64 --max-num-batched-tokens 704 \
      --no-enable-prefix-caching &

    python -m furiosa_opt_vllm.omni.asr_router \
      --host 127.0.0.1 --port 8103 \
      --workers http://127.0.0.1:8201,http://127.0.0.1:8202
    ```

=== "SGLang"

    ```bash
    python -m sglang.launch_server \
      --model-path Qwen/Qwen3-ASR-1.7B-hf --trust-remote-code
    ```
