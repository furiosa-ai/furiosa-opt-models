---
hide: [toc]
---

# K-EXAONE 236B A23B NVFP4A16

K-EXAONE requires four RNGD chips. Routed expert weights use NVFP4.
Activations and the KV cache use BF16. Use greedy sampling (`temperature=0`)
with cross-request prefix caching disabled.

The [vLLM plugin](../serving/vllm.md) accepts up to 1,024 new tokens per
launch. Each request can use up to 262,144 tokens including its output.
Concurrent requests share the cache, so only one request can reach that
limit with the allocation below.

```bash
vllm serve furiosa-ai/K-EXAONE-236B-A23B-NVFP4A16 \
  --revision 46e15999ffc859fe8cbcfd790b25483472602b41 \
  --tensor-parallel-size 4 --dtype bfloat16 --enforce-eager \
  --block-size 16 --kv-cache-memory-bytes 12976128000 \
  --max-model-len 262144 --max-num-batched-tokens 1024 --max-num-seqs 64 \
  --enable-chunked-prefill --no-enable-prefix-caching --generation-config vllm
```
