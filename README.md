<p align="center">
  <img src="docs/assets/furiosa.svg" alt="FuriosaAI" width="64">
</p>

<h1 align="center">furiosa-opt-models</h1>

<p align="center">
  <b>One model stack on FuriosaAI RNGD, for any serving engine.</b><br>
  furiosa-opt-engine runs typed model tasks; furiosa-opt-serve optionally adds HTTP. vLLM and SGLang use their own APIs through the repository's plugins.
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

- **Serving-engine integrations.** vLLM and SGLang use repository plugins to call `furiosa-opt-models` through Python. `furiosa-opt-serve` provides HTTP transport and media codecs around the separate typed `furiosa-opt-engine` API; see the [HTTP reference](docs/reference/serve.md).
- **Checkpoints, not conversions.** A Hugging Face checkpoint loads as it is when a compiled model fits its architecture; [Models](https://developer.furiosa.ai/furiosa-opt-models/models/) lists the ones that do.
- **One stack underneath.** The same compiled functions are callable directly from Python.
- **Measured continuously.** CI measures kernels, forward passes and serving on RNGD every night and on request for a pull request, and reports regressions.

## Architecture

The [architecture guide](docs/design/architecture.md) is the canonical package map. The [documentation site](docs/index.md) links serving and development guides.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
