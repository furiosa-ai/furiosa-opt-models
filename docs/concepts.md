# How a model runs on RNGD

A checkpoint runs as model functions compiled for RNGD when the integration is built.
Compilation fixes their shapes ahead of time, so each serving path accepts only what those functions can run and reports incompatible settings.
Package ownership is in the [architecture guide](design/architecture.md); serving API details are in the [engine reference](reference/engine.md) and [HTTP reference](reference/serve.md).

## Compiled ahead of time

Installing a plugin compiles every model function, which is why the first build takes minutes.
Loading a checkpoint loads those compiled functions and uploads the checkpoint's weights; serving compiles nothing.
A checkpoint loads when its config matches a compiled geometry, and the load refuses it otherwise, naming the compiled value it expected.

## Compiled limits

Four limits come from compilation:

| Limit | Bounds | Where you meet it |
| --- | --- | --- |
| Context window | Prompt and output tokens of one request | Startup names the window when the context length exceeds it |
| Rows per call | Tokens one device call processes, prompt chunks and decode rows together | Each serving path splits scheduled work at this limit |
| Cache block | Tokens per KV cache block | vLLM's `--block-size` must equal it, and the SGLang plugin sets the page size to it |
| Chips | Chips the model is compiled to split over | A refused tensor-parallel degree names the accepted ones |

A step split into several calls runs them one after another, so its time grows with its rows.

## Serving engines and model calls

Package boundaries are defined in the [architecture guide](design/architecture.md). The [serving guide](serving/index.md) owns the vLLM, SGLang, and opt-serve support matrix.

## Calls are asynchronous

A furiosa-opt-models call checks its inputs, submits its launches and returns device tensors before they finish, as PyTorch and JAX calls do.
Only copies to the host and explicit waits block, so the next step is prepared while the device still runs the current one.
[Using furiosa-opt-models from Python](serving/python.md#run-calls-asynchronously) lists the calls that wait.

## Refusals come first

Most refusals come before the device opens: unknown architectures, unsupported options, cache dtypes and placements.
The context window is checked once the model has loaded.
A refusal names the option or value and what is accepted; [Troubleshooting](reference/troubleshooting.md) lists the common ones with their fixes.
