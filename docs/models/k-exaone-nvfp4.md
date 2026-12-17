# K-EXAONE 236B A23B NVFP4A16

The vLLM plugin and the Rust engine example use four RNGD chips with eight
PEs each. Both run ordinary greedy generation with the model's own token
head. The optional draft model is unused.

## Checkpoint

The [inventory](inventory.json) pins the configuration as a fixture. Running
the model also requires all four weight shards and their index. To download
the full checkpoint with the Hugging Face CLI, run

```sh
export EXAONE_CHECKPOINT="$(hf download furiosa-ai/K-EXAONE-236B-A23B-NVFP4A16 \
  --revision 46e15999ffc859fe8cbcfd790b25483472602b41 \
  --include '*.json' '*.safetensors')"
```

Layer 0 has a dense feed-forward network. Each of the other 47 layers has
one shared expert and selects eight of 128 routed experts per token. Only the
routed expert weights use NVFP4. Each chip computes a quarter of each selected
expert and the shared expert. The chips add these contributions locally before
one all-reduce. Activations and the KV cache use BF16.

## Request limits

Use adaptive tiling. A forward call accepts 1 to 1,024 new token rows
across requests, with any subset selected for output. Each request can
contribute a different number of rows. The engine selects a sequence of
compiled kernels based on the row count and the selected outputs. Only the
last kernel can have padding. Padded rows never write KV entries or return
tokens.

Prompt and generation together can occupy up to 262,144 positions per
request. Three consecutive layers attend to the latest 128 tokens with
rotary positions. Every fourth layer attends to the full causal history
without rotation. These layers read paged history in 512-token windows.

## Run with vLLM

Install the [vLLM plugin](../serving/vllm.md) and
pass the downloaded checkpoint directory to vLLM. For example, to accept
long contexts and mix requests within the token budget, run

```sh
FURIOSA_VISIBLE_CHIPS=0,1,2,3 vllm serve "$EXAONE_CHECKPOINT" \
  --tensor-parallel-size 4 --dtype bfloat16 --enforce-eager \
  --block-size 16 --kv-cache-memory-bytes 12976128000 \
  --max-model-len 262144 --max-num-batched-tokens 1024 --max-num-seqs 64 \
  --enable-chunked-prefill --no-enable-prefix-caching --generation-config vllm
```

Use greedy requests with `temperature=0`. Each 16-token KV block occupies
786,432 bytes per chip across 48 layers. The example allocates 16,500 blocks
per chip. vLLM reserves a null block. One maximum-length sequence needs
16,384 blocks, so 64 concurrent sequences must share the cache budget.
For shorter contexts, lower both the context limit and the cache budget.

The runtime keeps each program and its workspace in HBM after first use.
With more than 13,824 cache blocks, the planner uses ten kernel variants
to keep the combined footprint near 1.20 GB per chip on the pinned SDK.
The 512- and 1,024-row kernels can each return up to 64 predictions.
With a smaller cache the planner can also select 256-row kernels or
project only one prediction for a 1,024-row prompt chunk.

## Run the Rust example

Supply identical i32 token IDs to all four chips. The engine replicates
the selected output IDs across the chips.

Create a workload file. All prompts in a batch must have the same length.
For example, this file requests eight generated tokens for one prompt.

```sh
cat >workload.json <<'JSON'
[{"batch":1,"prompt":2,"prompt_ids":[[17,35]],"output_tokens":8}]
JSON
export OPT_RUN_DIR="$(mktemp -d)"
cargo furiosa-opt run --release -p furiosa-opt-engine --example exaone_bench -- \
  "$EXAONE_CHECKPOINT" workload.json
```

The example assigns disjoint cache blocks to requests and ignores EOS.
By default it processes up to 1,024 prompt rows per call. It takes the
largest available chunk from 1,024, 512, 256, 128, 16, 4 or one row. Set
`EXAONE_CHUNK` or the workload field `"prompt_chunk"` to `128`, `256`, `512` or
`1024` to limit this size. The workload field takes precedence.

The 512- and 1,024-row kernels use 256-row attention chunks. Attention
preserves causal order and the routed experts see all chunks together.
Each chip gathers the selected hidden rows before vocabulary projection.
These kernels apply the FP4 projection scale after contraction, as in
single-prompt prefill. The grouped decode kernels apply the scale before
rounding each weight to BF16.

For batches of 128-token prompts, the runner can pack four prompts into
one 512-row call when the batch size is divisible by four. Otherwise it
can pack two into a 256-row call. The chunk limit still applies.

By default, sixteen 64-token requests share one 1,024-row call.
Each 256-row attention chunk handles four independent histories. The
vocabulary projection receives only the final row of each request.
With a smaller chunk limit, or for other short prompts whose length
divides 128, complete groups can share a 128-row call. That path selects
the final prediction of each request on the host. Set
`"pair_prompts": false` to prefill requests separately.

Each step after prefill consumes just the last
confirmed token from each request and generates one token per request.

After prefill, the runner uses the previous predictions in device memory
as the next input. If multiple prefill calls or all-row output require
compaction, the host collects the final prediction of each request and
uploads that first batch once. Every subsequent call consumes only IDs
the model has already predicted. The runner submits one dependent call
before waiting for host readback, drains the last output and checks all
four replicas. Generating N tokens takes N − 1 calls after prefill.
When there are multiple request views, the engine still copies their
rows into a single device input buffer.

Changing the batch or chunk size can change greedy output. For example,
a 128-row call that returns all predictions and a 256-row prefill call
split the key and value dot products into different numbers of FP32
partial sums. The different summation order can change the final BF16
keys and values in the cache even when the first predicted token agrees.
Later tokens can then diverge.

## Decode scheduling

The two- and four-row kernels process two requests at a time. Each request
selects eight experts independently. The eight- and 16-row kernels group
up to eight rows per expert. They usually project 16 groups at a time.
When an eight-group step would otherwise be left over, they run it first
and leave a full step available for next-layer prefetch.

Larger calls can use 32-, 64- and 128-row kernels. The planner considers
both the number of input rows and how many predictions must be returned.
For example, one 1,024-row launch can combine four 256-row attention tiles
and project up to 64 selected outputs. The engine reorders predictions to
match the caller's original selection.

Decode loads part of the attention output weight during QKV. This covers
two of twelve local output rows for the one-row kernel, four for the
four-row kernel and six for the 16-row kernel. It loads the remaining rows after the last gather of the
attention history. The preceding sparse layer stages the complete next
query weight for batches 1 and 4 and the key weight for batch 4.
At batch 16 it stages three quarters of the next query weight. The last
quarter loads during input preparation.

Decode normalizes Q and K on different halves of the available slices.
The sliding layers also rotate the two sets of heads together. The
router uses the normalized input packets directly.
For one and four rows, the routed and shared outputs stay in device
memory until the local addition and cross-chip residual reduction.

For short decode calls the loader supplies two FP32 factors per expert
projection. They let the device reconstruct BF16 weights using two BF16
products followed by a single rounding. The loader checks that these
products reproduce the original BF16 coefficient for every FP4 magnitude
and finite block scale. All expert scales in the pinned revision pass.
A different checkpoint can fail to load if a scale has no exact pair
among the candidates. The extra table occupies 188 KiB per chip.
Wide prefill uses the original coefficients.

## vLLM deployment notes

The plugin reserves 1,280,000,000 bytes per chip for K-EXAONE kernels and
temporary buffers before sizing the KV cache. An explicit
`--kv-cache-memory-bytes` must fit in the remaining space. Leave
`--num-gpu-blocks-override` unset for normal serving. If set, it cannot
exceed the number of whole blocks allowed by the KV budget.

With vLLM 0.31.0+cpu and PyTorch 2.13.0+cpu, a spawned engine can exit
with status 1 during shutdown after returning all requested tokens.
After releasing the executor and scheduler, vLLM calls
`torch.accelerator.empty_cache()` on the CPU build, which raises
`Cannot access accelerator device when none is available.` Check the
traceback and completion status separately. The in-process engine runs
the same cleanup code.

## Measurements

The runner performs one warmup and three timed runs per case. The file
`$OPT_RUN_DIR/results.json` contains the token IDs, elapsed time and output
tokens per second for each run. Timing includes cache allocation, prefill and decode.
Model loading is excluded.

## Check the decoder

The history test checks mixed sequence lengths through the final one of
512 cache partitions, each covering 512 tokens. The first-layer test needs PyTorch, NumPy and safetensors to
generate a CPU reference. It compares each chip's hidden states against that
reference for 1, 4, 16 and 128 input rows, both with an empty cache and
after a 128-token prefix.

```sh
cargo furiosa-opt test --release -p furiosa-opt-models --features test-support \
  --test exaone_history
export EXAONE_DENSE_ORACLE="$(mktemp -d)"
OPT_RUN_DIR="$EXAONE_DENSE_ORACLE" python scripts/exaone_dense_reference.py
cargo furiosa-opt test --release -p furiosa-opt-models --features test-support \
  --test exaone_dense -- --ignored
```
