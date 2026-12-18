# How a model runs on RNGD

A checkpoint runs as model functions that were compiled for RNGD when the plugin was built.
Compilation fixes their shapes ahead of time, so a server accepts only what the compiled functions can run and says so when it starts.
The serving frontend selects requests, assigns cache blocks, and applies token-selection policy.
Opt-engine's Rust sampler executes common sampling transforms for eligible requests, while frontend-specific policies stay in each frontend.

## Compiled ahead of time

Installing a plugin compiles every model function, which is why the first build takes minutes.
Loading a checkpoint loads those compiled functions and uploads the checkpoint's weights; serving compiles nothing.
A checkpoint loads when its config matches a compiled geometry, and the load refuses it otherwise, naming the compiled value it expected.

## Compiled limits

Four limits come from compilation:

| Limit | Bounds | Where you meet it |
| --- | --- | --- |
| Context window | Prompt and output tokens of one request | Startup names the window when the context length exceeds it |
| Rows per call | Tokens one device call processes, prompt chunks and decode rows together | Rust partitions a larger scheduler step into ordered calls |
| Cache block | Tokens per KV cache block | vLLM's `--block-size` must equal it, and the SGLang plugin sets the page size to it |
| Chips | Chips the model is compiled to split over | A refused tensor-parallel degree names the accepted ones |

A step split into several calls runs them one after another, so its time grows with its rows.

## The frontend and the engine

The frontend decides which requests run in each step; its adapter turns that step into engine calls, and the engine runs them on the device.
A plain greedy step can take token IDs directly from the device. Registered logits roots also provide vocabulary scores for [sampling, logprobs and logit controls](serving/index.md#sampling); each frontend's supported request fields are listed there.
[Integrating serving frontends](engine/frontends.md) describes their shared Rust APIs, and [Architecture](design/architecture.md#boundaries) lists each part's responsibilities.

## Calls are asynchronous

An engine call checks its inputs, submits its launches and returns device tensors before they finish, as PyTorch and JAX calls do.
Only copies to the host and explicit waits block, so the next step is prepared while the device still runs the current one.
[furiosa-opt-engine's Python API](reference/python.md#run-calls-asynchronously) lists the calls that wait.

## Refusals come first

Most refusals come before the device opens: unknown architectures, unsupported options, cache dtypes and placements.
The context window is checked once the model has loaded.
A refusal names the option or value and what is accepted; [Troubleshooting](reference/troubleshooting.md) lists the common ones with their fixes.
