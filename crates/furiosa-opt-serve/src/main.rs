use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use clap::{Parser, Subcommand};
use furiosa_opt_engine::{EngineConfig, EngineError, ServingEngine};
use furiosa_opt_serve::{
    BenchmarkPlan, BenchmarkWorkload, HttpServerConfig, ServeConfig, TextProcessors,
    benchmark::benchmark, serve,
};

#[derive(Debug, Parser)]
#[command(
    name = "furiosa-opt-serve",
    version,
    about = "Serving engine over opt-models Rust APIs; starts the HTTP server by default"
)]
struct Cli {
    #[arg(long, short, global = true, default_value = "furiosa-opt-serve.toml")]
    config: PathBuf,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Benchmark a configured model without starting an HTTP server.
    Bench {
        #[arg(long)]
        model: String,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        input_tokens: Option<usize>,
        #[arg(long)]
        vocab_size: Option<usize>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 128)]
        max_output_tokens: usize,
        #[arg(long, default_value_t = false)]
        ignore_eos: bool,
        #[arg(long, default_value_t = 32)]
        requests: usize,
        #[arg(long, default_value_t = 4)]
        concurrency: usize,
        #[arg(long, default_value_t = 4)]
        warmup_requests: usize,
    },
    /// Validate configured native model roots without opening devices.
    Inspect {
        #[arg(long)]
        model: Option<String>,
    },
}

#[tokio::main]
async fn main() {
    if let Err(error) = run(Cli::parse()).await {
        eprintln!("{error}");
        std::process::exit(exit_code(&error));
    }
}

fn exit_code(error: &EngineError) -> i32 {
    match error {
        EngineError::InvalidRequest(_) | EngineError::Unsupported(_) | EngineError::Config(_) => 2,
        EngineError::Capacity(_) | EngineError::RequestTooLarge(_) => 3,
        EngineError::Timeout => 4,
        EngineError::Cancelled => 5,
        EngineError::ModelUnavailable(_) | EngineError::NotFound(_) => 6,
        EngineError::Device(_)
        | EngineError::Transport(_)
        | EngineError::Io(_)
        | EngineError::Json(_)
        | EngineError::Toml(_)
        | EngineError::Internal(_) => 1,
    }
}

async fn run(cli: Cli) -> Result<(), EngineError> {
    let config = cli.config;
    match cli.command {
        None => {
            let (config, http, serve_config) = load_config(&config)?;
            let engine = Arc::new(ServingEngine::new(config).await?);
            let serving = serve(Arc::clone(&engine), http, serve_config).await;
            let shutdown = engine.shutdown().await;
            match (serving, shutdown) {
                (Ok(()), Ok(())) => Ok(()),
                (Err(error), Ok(())) => Err(error),
                (Ok(()), Err(error)) => Err(error),
                (Err(server_error), Err(shutdown_error)) => Err(EngineError::Internal(format!(
                    "HTTP server failed: {server_error}; engine shutdown failed: {shutdown_error}"
                ))),
            }
        }
        Some(Command::Bench {
            model,
            prompt,
            input_tokens,
            vocab_size,
            seed,
            max_output_tokens,
            ignore_eos,
            requests,
            concurrency,
            warmup_requests,
        }) => {
            let workload = BenchmarkWorkload::new(requests, concurrency, warmup_requests)?;
            let plan = match (prompt, input_tokens, vocab_size) {
                (Some(prompt), None, None) => {
                    BenchmarkPlan::new(model, prompt, max_output_tokens, workload)?
                }
                (None, Some(input_tokens), Some(vocab_size)) => BenchmarkPlan::random_token_ids(
                    model,
                    input_tokens,
                    vocab_size,
                    seed,
                    max_output_tokens,
                    workload,
                )?,
                _ => {
                    return Err(EngineError::InvalidRequest(
                        "provide either --prompt or both --input-tokens and --vocab-size".into(),
                    ));
                }
            }
            .with_ignore_eos(ignore_eos);
            let (config, _, serve_config) = load_config(&config)?;
            let engine = ServingEngine::new(config).await?;
            let report = async {
                let text_processors = if plan.requires_text_processing() {
                    Some(TextProcessors::load(&engine, &serve_config).await?)
                } else {
                    None
                };
                benchmark(&engine, text_processors.as_ref(), plan).await
            }
            .await;
            let shutdown = engine.shutdown().await;
            let report = match (report, shutdown) {
                (Ok(report), Ok(())) => report,
                (Err(error), Ok(())) | (Ok(_), Err(error)) => return Err(error),
                (Err(report_error), Err(shutdown_error)) => {
                    return Err(EngineError::Internal(format!(
                        "benchmark failed: {report_error}; engine shutdown failed: {shutdown_error}"
                    )));
                }
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Some(Command::Inspect { model }) => {
            let (config, _, _) = load_config(&config)?;
            let report = ServingEngine::inspect_config(&config, model.as_deref()).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
}

fn load_config(path: &Path) -> Result<(EngineConfig, HttpServerConfig, ServeConfig), EngineError> {
    parse_config(&std::fs::read_to_string(path)?)
}

// Keep the CLI's existing flat TOML layout while the library separates engine and HTTP settings.
fn parse_config(text: &str) -> Result<(EngineConfig, HttpServerConfig, ServeConfig), EngineError> {
    let mut value: toml::Value = toml::from_str(text)?;
    let serve = ServeConfig::take_from_engine_toml(&mut value)?;
    let table = value
        .as_table_mut()
        .ok_or_else(|| EngineError::Config("configuration must be a TOML table".into()))?;
    let defaults = HttpServerConfig::default();
    let mut bind = defaults.bind();
    let mut api_key_env = defaults.api_key_env().map(str::to_owned);
    let mut max_request_bytes = defaults.max_request_bytes();
    if let Some(value) = table.remove("bind") {
        bind = value.try_into()?;
    }
    if let Some(value) = table.remove("api_key_env") {
        api_key_env = Some(value.try_into()?);
    }
    if let Some(limits) = table.get_mut("limits").and_then(toml::Value::as_table_mut)
        && let Some(value) = limits.remove("max_request_bytes")
    {
        max_request_bytes = value.try_into()?;
    }
    let config: EngineConfig = value.try_into()?;
    let http = HttpServerConfig::new(bind, api_key_env, max_request_bytes)?;
    Ok((config, http, serve))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serving_is_the_default_with_or_without_configuration_options() {
        let cli = Cli::try_parse_from(["furiosa-opt-serve"]).unwrap();
        assert!(cli.command.is_none());
        assert_eq!(cli.config, PathBuf::from("furiosa-opt-serve.toml"));
        let cli = Cli::try_parse_from(["furiosa-opt-serve", "--config", "custom.toml"]).unwrap();
        assert!(cli.command.is_none());
        assert_eq!(cli.config, PathBuf::from("custom.toml"));
        assert!(Cli::try_parse_from(["furiosa-opt-serve", "serve"]).is_err());
    }

    #[test]
    fn config_is_global_for_each_explicit_command() {
        for command in ["bench", "inspect"] {
            for arguments in [
                vec![
                    "furiosa-opt-serve",
                    "--config",
                    "custom.toml",
                    command,
                    "--model",
                    "qwen3",
                ],
                vec![
                    "furiosa-opt-serve",
                    command,
                    "--model",
                    "qwen3",
                    "--config",
                    "custom.toml",
                ],
            ] {
                let cli = Cli::try_parse_from(arguments).unwrap();
                assert_eq!(cli.config, PathBuf::from("custom.toml"));
                match cli.command {
                    Some(Command::Bench { model, .. }) => {
                        assert_eq!(command, "bench");
                        assert_eq!(model, "qwen3");
                    }
                    Some(Command::Inspect { model }) => {
                        assert_eq!(command, "inspect");
                        assert_eq!(model.as_deref(), Some("qwen3"));
                    }
                    None => panic!("explicit command must not select default serving"),
                }
            }
        }
    }

    #[test]
    fn cli_toml_separates_http_settings_from_typed_task_limits() {
        let (engine, http, serve) = parse_config(
            r#"
    bind = "127.0.0.1:9000"
    api_key_env = "OPT_SERVE_API_KEY"
    [limits]
    max_request_bytes = 1024
    max_batch_items = 8
    [limits.input]
    max_text_bytes = 4096
    max_media_bytes = 8192
    "#,
        )
        .unwrap();
        assert_eq!(http.bind(), "127.0.0.1:9000".parse().unwrap());
        assert_eq!(http.api_key_env(), Some("OPT_SERVE_API_KEY"));
        assert_eq!(http.max_request_bytes(), 1024);
        assert_eq!(serve.input_limits().max_text_bytes, 4096);
        assert_eq!(serve.input_limits().max_media_bytes, 8192);
        assert_eq!(engine.limits().max_batch_items, 8);
        assert!(serve.models().is_empty());
    }

    #[test]
    fn cli_http_defaults_and_input_defaults_are_independent() {
        let (engine, http, serve) = parse_config("").unwrap();
        assert_eq!(http.bind(), HttpServerConfig::default().bind());
        assert_eq!(
            http.max_request_bytes(),
            HttpServerConfig::default().max_request_bytes()
        );
        assert_eq!(
            serve.input_limits().max_text_bytes,
            ServeConfig::default().input_limits().max_text_bytes
        );
        assert!(serve.models().is_empty());
        assert!(toml::from_str::<EngineConfig>("bind = '127.0.0.1:9000'").is_err());
        assert!(
            toml::from_str::<EngineConfig>(
                "[limits]\nmax_request_bytes = 1024\nmax_batch_items = 8"
            )
            .is_err()
        );
        assert!(parse_config("unknown_http_setting = 1").is_err());
    }
}
