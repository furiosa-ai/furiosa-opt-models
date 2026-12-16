# K-EXAONE 236B A23B NVFP4A16

The Rust engine example `exaone_bench` runs greedy generation on four RNGD
chips with eight PEs each. It takes token IDs and returns token IDs. Python
bindings, framework serving and a learned draft model are outside this example.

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

Use `Tiling::Adaptive` and supply identical i32 token IDs to each chip.
The engine replicates the selected IDs across all four chips.

| Total new rows across requests in one forward call | Rows that can return a token |
| ---: | ---: |
| 1, 4 or 16 | Any subset |
| 128 | At most one, or all 128 for packed prompts or verification |
| 256 | At most two |
| 512 | At most four |
| 1,024 | At most sixteen |

Allocate 16-token blocks for each request. Prompt and generation together
can occupy up to 2,560 positions per request. Three consecutive layers attend
to the latest 128 tokens with rotary positions. Every fourth layer attends
to the full causal history without rotary positions.

## Run greedy generation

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

A 512-row call uses 256-row attention chunks. A 1,024-row call uses
256-row chunks when returning at most one token and 128-row chunks when
returning two to sixteen tokens. In both cases attention preserves causal
order and the routed experts see all chunks together.

For batches of 128-token prompts, the runner can pack four prompts into
one 512-row call when the batch size is divisible by four. Otherwise it
can pack two into a 256-row call. The chunk limit still applies.

By default, sixteen 64-token requests share one 1,024-row call.
Each 128-row attention chunk handles two independent histories. The
vocabulary projection receives only the final row of each request.
With a smaller chunk limit, or for other short prompts whose length
divides 128, complete groups can share a 128-row call. That path selects
the final prediction of each request on the host. Set
`"pair_prompts": false` to prefill requests separately.

Use batches of 1, 4 or 16 for ordinary greedy generation. Each step after prefill consumes just the last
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

Checks for exact token agreement with ordinary greedy decoding cover only
the validated workloads. The engine does not guarantee bitwise batch
invariance for other inputs, grouping choices or chunk sizes.

## Decode scheduling

The four-row path processes two requests at a time. Each request selects
eight experts independently. The 16-row path groups requests that select
the same expert into groups of up to eight rows. It projects sixteen
groups at a time. When the number of octets is odd, it projects eight
groups first. This avoids loading eight unnecessary weight shards and
leaves a full step available for next-layer prefetch.

Decode loads part of the attention output weight during QKV. This covers
two of twelve local output rows for batch 1, four for batch 4 and six for
batch 16. It loads the remaining rows after the last gather of the
attention history. The preceding sparse layer stages the complete next
query weight for batches 1 and 4 and the key weight for batch 4.
At batch 16 it stages three quarters of the next query weight. The last
quarter loads during input preparation.

Decode normalizes Q and K on different halves of the available slices.
The sliding layers also rotate the two sets of heads together. The
router uses the normalized input packets directly.
For one and four rows, the routed and shared outputs stay in device
memory until the local addition and cross-chip residual reduction.

For 1-, 4- and 16-row calls the loader supplies two FP32 factors per expert
projection. They let the device reconstruct BF16 weights using two BF16
products followed by a single rounding. The loader checks that these
products reproduce the original BF16 coefficient for every FP4 magnitude
and finite block scale. All expert scales in the pinned revision pass.
A different checkpoint can fail to load if a scale has no exact pair
among the candidates. The extra table occupies 188 KiB per chip.
Wide prefill uses the original coefficients.

## Measurements

The runner performs one warmup and three timed runs per case. The file
`$OPT_RUN_DIR/results.json` contains the token IDs, elapsed time and output
tokens per second for each run. Timing includes cache allocation, prefill and decode.
Model loading is excluded.

## Check the decoder

The history test checks mixed sequence lengths across five 512-token cache
partitions. The first-layer test needs PyTorch, NumPy and safetensors to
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
