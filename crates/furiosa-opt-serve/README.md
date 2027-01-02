# furiosa-opt-serve

`furiosa-opt-serve` is an optional Rust HTTP serving engine built on the typed `furiosa-opt-engine` core. Applications that need typed model tasks without HTTP can depend on [`furiosa-opt-engine`](../../docs/reference/engine.md) alone.

Use the [opt-engine reference](../../docs/reference/engine.md) for the task API and lifecycle, the [HTTP reference](../../docs/reference/serve.md) for routes, request fields, defaults, and configuration, and the [serving guide](../../docs/serving/index.md) for the supported model and feature matrix.

## Install the binary

Follow the [installation guide](../../docs/getting-started/installation.md) for the driver, host toolchain, and `cargo-binstall` setup. Install the NPU compiler, then build and install the serving binary:

```bash
cargo binstall --git https://github.com/furiosa-ai/furiosa-opt-preview cargo-furiosa-opt
cargo furiosa-opt install --git https://github.com/furiosa-ai/furiosa-opt-models --locked furiosa-opt-serve
```

`cargo install` builds in release mode by default; the `furiosa-opt` wrapper also embeds the required NPU kernels. This repository does not distribute a prebuilt serving binary for `cargo-binstall`.

## Run the service

Build and run the CLI from the workspace with a TOML configuration file:

```bash
cargo furiosa-opt run -p furiosa-opt-serve --release -- --config furiosa-opt-serve.toml
```

The configuration selects a model alias and the NPU chips for its registered topology:

```toml
[[models]]
alias = "qwen3"
checkpoint = "/models/qwen3-0.6b"
chips = [0]
```

The binary serves by default. The `inspect` subcommand validates configured native model roots without opening devices:

```bash
furiosa-opt-serve --config furiosa-opt-serve.toml
furiosa-opt-serve inspect --config furiosa-opt-serve.toml --model qwen3
```

`--config` is global and may appear before or after `inspect`; `--help` lists options and `--version` prints the version. The CLI keeps one flat TOML file and separates engine, HTTP, and processing settings before startup. See the [HTTP reference](../../docs/reference/serve.md#configuration) for those settings and their defaults.

## Use the Rust library

Add opt-serve and opt-engine to an application that needs HTTP:

```toml
[dependencies]
furiosa-opt-serve = { git = "https://github.com/furiosa-ai/furiosa-opt-models" }
furiosa-opt-engine = { git = "https://github.com/furiosa-ai/furiosa-opt-models" }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

Construct the typed engine, pass its shared handle to the server, then shut down the engine after the listener returns:

```rust
use furiosa_opt_engine::{Engine, EngineConfig};
use furiosa_opt_serve::{HttpConfig, ProcessingConfig, serve};
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = EngineConfig::load("models.toml")?;
    let engine = Arc::new(Engine::new(config).await?);
    let serving = serve(
        Arc::clone(&engine),
        HttpConfig::default(),
        ProcessingConfig::default(),
    )
    .await;
    let shutdown = engine.shutdown().await;

    match (serving, shutdown) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(server), Ok(())) => Err(server.into()),
        (Ok(()), Err(engine)) => Err(engine.into()),
        (Err(server), Err(engine)) => Err(format!(
            "HTTP server failed: {server}; engine shutdown failed: {engine}"
        )
        .into()),
    }
}
```

`models.toml` contains the engine configuration. Library callers pass listener settings through `HttpConfig` and text/protocol choices through `ProcessingConfig`; unlike the CLI, they do not need to combine the three in one file. Applications that call model tasks without HTTP can use opt-engine directly. The HTTP reference documents server lifecycle and configuration.
