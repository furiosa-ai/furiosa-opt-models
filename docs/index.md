---
hide: [navigation, toc]
---

<div class="hero" markdown>

<div class="hero__copy" markdown>

# Serve models on FuriosaAI RNGD

One model stack on RNGD supports vLLM, SGLang, and the optional Rust HTTP serving engine. See [Architecture](design/architecture.md) for package boundaries.

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[Supported models](models/index.md){ .md-button }

</div>

<div class="hero__install" markdown>

With `cargo-furiosa-opt` on your `PATH` ([Installation](getting-started/installation.md#install-the-compiler)), install a plugin from the repository root and serve a checkpoint:

=== "vLLM"

    --8<-- "docs/getting-started/installation.md:vllm"

    --8<-- "docs/getting-started/quickstart.md:vllm-serve"

=== "SGLang"

    --8<-- "docs/getting-started/installation.md:sglang"

    --8<-- "docs/getting-started/quickstart.md:sglang-serve"

</div>

</div>

## What do you want to do?

<div class="grid cards quad" markdown>

-   :octicons-server-24:{ .lg .middle } __Serve a model__

    ---

    Run an OpenAI-compatible server for text generation, embeddings or reranking.

    [Serving :octicons-arrow-right-24:](serving/index.md)

-   :octicons-graph-24:{ .lg .middle } __Check performance__

    ---

    See what CI measures and how it blocks a regression.

    [Performance :octicons-arrow-right-24:](models/index.md#how-availability-is-kept)

-   :octicons-cpu-24:{ .lg .middle } __Call furiosa-opt-models__

    ---

    Load a checkpoint and call it from Python without a serving engine.

    [Using furiosa-opt-models from Python :octicons-arrow-right-24:](serving/python.md)

-   :octicons-plus-circle-24:{ .lg .middle } __Add a model__

    ---

    Compose a checkpoint's architecture from modules the models crate already has.

    [Adding a model :octicons-arrow-right-24:](develop/add-model.md)

</div>

The [architecture guide](design/architecture.md) defines package ownership. [Concepts](concepts.md) explains compiled model limits; the [serving guide](serving/index.md) compares serving-engine support.
