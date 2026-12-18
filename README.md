<p align="center">
  <img src="docs/assets/furiosa.svg" alt="FuriosaAI" width="64">
</p>

<h1 align="center">furiosa-opt-models</h1>

<p align="center">
  <b>One model stack on FuriosaAI RNGD, for any serving frontend.</b><br>
  furiosa-opt-serve, vLLM, and SGLang serve Hugging Face checkpoints through their own APIs, using the same model functions written in Rust.
</p>

<p align="center">
  <a href="https://github.com/furiosa-ai/furiosa-opt-models/actions/workflows/ci.yml"><img src="https://github.com/furiosa-ai/furiosa-opt-models/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://developer.furiosa.ai/furiosa-opt-models/"><img src="https://img.shields.io/badge/docs-read-blue" alt="Documentation"></a>
  <a href="https://p.us3.datadoghq.com/sb/50b6828c-954c-11f0-ab6d-e612f3089d3f-50fb7cc2d833995137d3178e5aeb4c13"><img src="https://img.shields.io/badge/benchmarks-nightly-0b0b0b" alt="Benchmarks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License"></a>
</p>

<p align="center">
  <a href="https://developer.furiosa.ai/furiosa-opt-models/getting-started/installation/"><b>Installation</b></a> ·
  <a href="https://developer.furiosa.ai/furiosa-opt-models/getting-started/quickstart/"><b>Quickstart</b></a> ·
  <a href="https://developer.furiosa.ai/furiosa-opt-models/models/"><b>Models</b></a> ·
  <a href="https://developer.furiosa.ai/furiosa-opt-models/models/#how-availability-is-kept"><b>Performance</b></a> ·
  <a href="https://developer.furiosa.ai/furiosa-opt-models/design/architecture/"><b>Developer guide</b></a>
</p>

> [!WARNING]
> furiosa-opt-models is experimental. APIs, supported models and performance may change between versions without notice, and compatibility is not guaranteed until a stable release.

## Quickstart

With `cargo-furiosa-opt` installed ([Installation](https://developer.furiosa.ai/furiosa-opt-models/getting-started/installation/)), install the vLLM plugin from a clone of this repository and serve a checkpoint:

```bash
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu ./integrations/furiosa-opt-vllm
vllm serve Qwen/Qwen3-1.7B
```

The compiler comes from [furiosa-opt-preview](https://github.com/furiosa-ai/furiosa-opt-preview), where the next `cargo-furiosa-opt` release lands first: this repository uses compiler and `furiosa-opt-std` features that the latest release does not have yet.

The server speaks vLLM's OpenAI-compatible API; [Quickstart](https://developer.furiosa.ai/furiosa-opt-models/getting-started/quickstart/) shows SGLang and a first request.

## What you get

The stack combines reusable model functions, shared engine APIs, and serving adapters on RNGD.

- **Frontend agnostic.** The models and Rust engine know no serving frontend. `furiosa-opt-serve` calls Rust directly; thin vLLM and SGLang plugins keep frontend APIs and scheduling, while opt-engine provides model execution and cache storage.
- **Checkpoints, not conversions.** A Hugging Face checkpoint loads as it is when a compiled model fits its architecture; [Models](https://developer.furiosa.ai/furiosa-opt-models/models/) lists the ones that do.
- **One engine underneath.** The same compiled functions are callable from Python without a frontend.
- **Measured continuously.** CI measures kernels, forward passes and serving on RNGD every night and on request for a pull request, and reports regressions.

## How it fits together

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/stack-dark.svg"><img src="docs/assets/stack-light.svg" alt="furiosa-opt-serve, vLLM, and SGLang frontends share Rust opt-engine and opt-models APIs on RNGD. furiosa-opt-serve calls opt-engine directly; the vLLM and SGLang plugins use the Python binding." width="592"></picture></p>

- **Plugins.** [`furiosa-opt-vllm`](integrations/furiosa-opt-vllm/README.md) and [`furiosa-opt-sglang`](integrations/furiosa-opt-sglang/README.md) adapt each frontend.
- **Engine.** [`furiosa-opt-engine`](crates/furiosa-opt-engine/README.md) exposes Rust APIs for checkpoint loading, model execution and KV-cache ownership, with Python bindings for frontend adapters.
- **Batch boundary.** For each scheduled input group, an adapter sends all rows to Rust in one call, and Rust partitions execution at compiled model limits. Sampling, output reads and completion polling also use batch APIs; model-based speculative decoding batches independent requests per token step, and media encoding batches items by modality.
- **furiosa-opt-serve.** [`furiosa-opt-serve`](crates/furiosa-opt-serve/README.md) calls opt-engine directly without Python and implements request scheduling, routing, HTTP/CLI protocols, and wire compatibility. Its crate README describes its scope and design and links the public Rust API. “Bring Your Own Frontend” means applications can use `furiosa-opt-serve` or supply another frontend over the same opt-engine Rust APIs.
- **Binding.** `furiosa-opt-python` is the engine's Python binding, the extension module the `furiosa_opt_engine` wheel installs.
- **Models.** [`furiosa-opt-models`](crates/furiosa-opt-models/README.md) holds the model functions, written in Rust.
- **Docs.** [`docs`](docs/index.md) is the source of the documentation site.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
