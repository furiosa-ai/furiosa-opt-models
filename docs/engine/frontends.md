# Integrating serving frontends

A serving frontend owns the request API, scheduling, and token-selection policy.
vLLM and SGLang are serving frameworks that provide frontends; their plugins adapt those frontends to opt-engine.
In this repository, `frontend` names the engine caller and `framework` names the external vLLM or SGLang package.

A plugin turns each scheduler step into engine requests and returns the rows the frontend needs from them.
This page shows that mapping for vLLM and SGLang; [Using the engine](python.md) introduces requests and the cache.

## Map a scheduled chunk to a request

Each scheduled sequence becomes one `engine.decoder.Request`: the blocks that hold it, a list for each cache group, the positions they already hold, its new tokens and the rows to return.
The frontend assigns blocks, and the plugin translates its assignment into block IDs:

=== "vLLM"

    vLLM assigns block IDs directly, so they pass through unchanged:

    ```python
    blocks = [2, 5]  # the request's block IDs from vLLM's block table
    # 20 positions cached, in the cache's one group of layers
    request = engine.decoder.Request([blocks], 20, tokens, engine.decoder.Keep.LAST)
    ```

=== "SGLang"

    SGLang assigns token locations, and its page size equals the compiled block size.
    A page's start location divided by the block size is its block ID:

    ```python
    block = decoder.cache.pools[0].block  # tokens one cache block holds
    pages = [32, 80]  # page-start locations from SGLang's request table
    blocks = [location // block for location in pages]  # [2, 5] for blocks of 16 tokens
    request = engine.decoder.Request([blocks], 20, tokens, engine.decoder.Keep.LAST)
    ```

A scheduler step can hold more rows than one call takes, so the plugin splits it into bounded calls in order.

## Return the rows the frontend needs

| Chunk | `keep` |
| --- | --- |
| Part of a prompt that continues in a later step | `Keep.NONE`: the call only writes keys and values |
| The last chunk of a prompt, or a decode step | `Keep.LAST`: the row the frontend samples from |
| Prompt logprobs or pooling | `Keep.ALL`: every appended row |

Token-output roots keep greedy tokens on the device, including SGLang speculative verification and vLLM token-only fallback.
For ordinary generation, a plugin selects a registered `Output.LOGITS` root when one exists.
`sampling.sample_hbm_batch` waits for those submissions, copies their FP32 logits to host memory, and applies request-local Rust sampling in one Python/Rust call; it does not sample on the device.
The optional `vocabulary` excludes padded output columns, and packed masks use LSB-first bytes.

Rust owns temperature, top-k/top-p/min-p, penalties, token bias and masks, and per-request RNG history.
vLLM keeps its native path for processors and score-reporting contracts outside that normalized subset, and restores sampler snapshots when its scheduler rolls output back.
SGLang maps its ordinary request settings and grammar masks to the same core; its logprob reporting, custom processors and watermarking remain unsupported.
For SGLang logits output, the plugin resolves host sampling before the next dependent submission and uploads one I32 token vector for its existing device-feed contract. This synchronizes that path and adds four bytes per selected token.
Frontends retain scheduling and completion handling.
The complete conditions are in each plugin: [`greedy` in vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/__init__.py) and [`device_argmax` in SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/__init__.py).

## Keep the cache allocation alive

The frontend owns request lifetimes and block assignments; the engine owns the cache's device storage.
Evicting a request releases its block assignments, not the cache allocation, and SGLang's offload and relocation copy token rows without moving the allocation.

## SGLang specifics

- SGLang rewrites some checkpoint geometry for its own kernels, so the plugin loads the engine from the original checkpoint config with the user's overrides.
- With the overlap schedule, SGLang schedules the next step and processes the last one while the device runs. Recurrent state and embeddings are read back within their step, so the plugin turns overlap off for them.
- Mixed chunks interleave prompt chunks with the running requests' decode rows in one step.

The full step logic is in [`generation/sequence.py` of vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/sequence.py) and [of SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/sequence.py).

The vLLM adapter selects the shared sampler per request, so a scored or constrained sibling does not switch another request's RNG or penalty implementation. Mixed batches copy each used submission once, pass native rows through `sample_batch`, and select only fallback rows with projected vLLM metadata. Grammar-constrained requests stay in the masked framework path. Inactive built-in processors permit mixed routing. Active indexed processors require the full framework batch when rows would be projected; all-native batches implement supported built-in policies in Rust. Active thinking budgets keep the entire step in the framework path; all-native device rows use `sample_hbm_batch`. A previously native request that needs framework-only handling calls `observe_batch` with the actual emitted tokens, advancing its native stream and history and retaining pre-step rollback snapshots. It can return to native sampling without stale state.

Chunks with no kept rows finish inside the engine, which releases their full output backing before issuing another chunk. Useful output rows retain their asynchronous completion contract.
