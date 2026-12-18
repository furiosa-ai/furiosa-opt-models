# Troubleshooting

Match the message to an entry to identify its cause and fix.

## Installation

Installation failures usually come from mismatched compiler snapshots or missing cross-compilation tools.

### The kernel was expanded by another rev

The installed compiler is another snapshot than the one `Cargo.toml` pins, typically after pulling a change that moved the pin.

```text
error: this kernel was expanded by rev <kernel rev>, but the driver is rev <driver rev>
```

Install the pinned snapshot again, as [Install the compiler](../getting-started/installation.md#install-the-compiler) shows.

### The aarch64 C headers are missing

The compiler links the NPU programs with the aarch64 cross toolchain, which it does not ship; install it with `sudo apt install gcc-aarch64-linux-gnu libc6-dev-arm64-cross`.

```text
fatal error: bits/wordsize.h: No such file or directory
```

## Startup

Startup validates context limits, frontend options, and chip placement before accepting requests.

### The context length exceeds the compiled window

The server's context, the checkpoint's own length unless an option sets it, exceeds the window its decoder is compiled for.

```text
furiosa-opt-vllm requires max_model_len at most 131072
furiosa-opt-sglang requires context_length at most 131072
```

Pass at most the number in the message as `--max-model-len` (vLLM) or `--context-length` (SGLang).

### One full-length request does not fit in cache memory

The window fits, but the KV cache of one request at that length does not fit in device memory.

```text
ValueError: To serve at least one request with the model's max seq len (262144), (84.0 GiB KV cache is needed, which is larger than the available KV cache memory (35.09 GiB).
```

Pass `--max-model-len -1` so that vLLM takes the longest length that fits, or pass the length the message estimates.

### An option is refused

The plugin cannot honor the option, and the message states what it accepts.

```text
furiosa_opt_vllm.admission.Refused: furiosa-opt-vllm serves no LoRA adapter
```

Remove the option, or set a value from [vLLM options](../serving/vllm.md#options) or [SGLang options](../serving/sglang.md#options).

### The checkpoint has no compiled cache dtype

The decoder is compiled without that KV cache dtype.

```text
the model has no specialization for cache dtype ..., compiled ...
```

Drop `--kv-cache-dtype` or pick a compiled one; the KV cache column of [Models](../models/index.md#available-models) lists them.

### No chip is free

Another process holds the chip, or no installed chip matches the selection.

```text
npu0 is already reserved by another process
invalid request: no placement candidates
```

Stop your own server that holds it, or select free chips with `FURIOSA_VISIBLE_CHIPS`; do not stop another user's process.
If `/dev/rngd` is missing, install the RNGD driver as described in [Installing Prerequisites](https://developer.furiosa.ai/latest/en/get_started/prerequisites.html).

### A chip index is malformed

The engine's `Placement.visible`, which both plugins open their chips with, and the runtime's automatic placement read `FURIOSA_VISIBLE_CHIPS` as comma-separated chip numbers, such as `0,1` ([Environment variables](environment.md)); vLLM also reads it when it applies `--device-ids`.

```text
FURIOSA_VISIBLE_CHIPS: `a` is not a chip index
ValueError: Non-integer device ID 'a' is not supported by cpu.
```

### Too few chips are listed

A server opens one listed chip for every tensor-parallel rank of every data-parallel replica.

```text
IndexError: FURIOSA_VISIBLE_CHIPS lists 2 chips, none at position 2
```

List as many chips in `FURIOSA_VISIBLE_CHIPS`, or lower the tensor- or data-parallel size.

### Profiling records nothing

Device spans need a tracing subscriber that exists before the functions load.

```text
furiosa-opt: FURIOSA_OPT_PROFILE requested profiling, but no subscriber listens on span::npu; install a tracing subscriber before loading functions; profiling is disabled
```

Run a forward test, whose harness installs one ([Reproduce a benchmark](../develop/testing.md#reproduce-a-benchmark)).

## While serving

A device launch failed, which fails the device: every later call on it raises `OSError`.
Restart the server and resubmit the affected requests; with the engine API, follow [Errors and limits](../engine/python.md#errors-and-limits).

## Benchmarks

Benchmark comments report either a measured regression or an unavailable comparison.

### A pull request comment lists a regression

Each line names a measurement, its base and pull request values, and the budget it exceeds ([Regression gate](../models/index.md#regression-gate)).
Start with the lowest level that shows a regression, then compare matched workloads before you assign a cause.

### The comment says the comparison is unavailable

The benchmark job failed before it compared, for example while serving or publishing; the linked CI run shows the failed step.

```text
Measurements or comparison unavailable; see CI.
```
