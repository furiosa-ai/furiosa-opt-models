# Integrating serving frontends

A serving frontend owns its request API, scheduling, and token-selection policy. A plugin turns each scheduled step into engine calls and returns the rows the frontend needs. This page describes that shared contract; [vLLM](../reference/vllm.md#options) and [SGLang](../reference/sglang.md#requests) describe their own adapters. [Using the engine](python.md) introduces requests and the cache.

## Map a scheduled chunk to a request

A scheduled sequence is represented by one or more `engine.decoder.Request` values when its rows cross token-source or call boundaries. Each request carries a block-ID list for every cache group, the number of positions already cached, its new tokens, and the rows to return. The frontend assigns blocks, and its plugin translates those assignments into the engine's block IDs.

A scheduler step can hold more rows than one engine call accepts. The plugin passes scheduled rows and caller-owned `Weights` to `Decoder.forward_scheduled_batch`; the engine splits them into bounded calls in order. Chunks with no kept rows finish inside the engine, releasing their output backing before the next chunk; useful output rows retain their asynchronous completion contract.

## Return the rows the frontend needs

The `keep` setting chooses which rows a call returns:

| Chunk | `keep` |
| --- | --- |
| Part of a prompt that continues in a later step | `Keep.NONE`: the call only writes keys and values |
| The last chunk of a prompt, or a decode step | `Keep.LAST`: the row used to select the next token |
| Pooling over all positions | `Keep.ALL`: every appended row |

A token-output decoder returns greedy tokens on the device, which the next call can use without a host copy. The frontend retains scheduling and completion handling; [Sampling](../serving/index.md#sampling) lists each frontend's request limits.

## Keep the cache allocation alive

The frontend owns request lifetimes and block assignments; the engine owns the cache's device storage. Evicting a request releases its block assignments, while the cache allocation stays alive for other requests.

## Choose request policy

`furiosa-opt-serve` consumes opt-engine's device-selected greedy tokens. It rejects non-default sampling controls, structured constraints, and logprob requests before execution. The vLLM and SGLang plugins retain their own frontend policies; this serving frontend adds no shared sampler or framework rollout.
