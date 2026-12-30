use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use furiosa_opt_serve::{
    BenchmarkPlan, BenchmarkWorkload, HttpServer, HttpServerConfig, ServeError, ServingEngine,
    ServingEngineConfig,
};

mod third_party;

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
    /// Print the third-party license notices embedded in this executable.
    Licenses,
}

#[tokio::main]
async fn main() {
    if let Err(error) = run(Cli::parse()).await {
        eprintln!("{error}");
        std::process::exit(error.exit_code());
    }
}

async fn run(cli: Cli) -> Result<(), ServeError> {
    let config = cli.config;
    match cli.command {
        None => {
            let (config, http) = load_config(&config)?;
            http.validate()?;
            let engine = ServingEngine::start(config).await?;
            HttpServer::start(engine, http).await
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
                    return Err(ServeError::InvalidRequest(
                        "provide either --prompt or both --input-tokens and --vocab-size".into(),
                    ));
                }
            }
            .with_ignore_eos(ignore_eos);
            let (config, _) = load_config(&config)?;
            let engine = ServingEngine::start(config).await?;
            let report = engine.benchmark(plan).await;
            let shutdown = engine.shutdown().await;
            let report = report?;
            shutdown?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Some(Command::Inspect { model }) => {
            let (config, _) = load_config(&config)?;
            let report = ServingEngine::inspect_config(&config, model.as_deref()).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Some(Command::Licenses) => {
            print!("{}", third_party::NOTICES);
            Ok(())
        }
    }
}

fn load_config(path: &Path) -> Result<(ServingEngineConfig, HttpServerConfig), ServeError> {
    parse_config(&std::fs::read_to_string(path)?)
}

// Keep the CLI's existing flat TOML layout while the library separates engine and HTTP settings.
fn parse_config(text: &str) -> Result<(ServingEngineConfig, HttpServerConfig), ServeError> {
    let mut value: toml::Value = toml::from_str(text)?;
    let table = value
        .as_table_mut()
        .ok_or_else(|| ServeError::Config("configuration must be a TOML table".into()))?;
    let mut http = HttpServerConfig::default();
    if let Some(bind) = table.remove("bind") {
        http.bind = bind.try_into()?;
    }
    if let Some(api_key_env) = table.remove("api_key_env") {
        http.api_key_env = Some(api_key_env.try_into()?);
    }
    if let Some(limits) = table.get_mut("limits").and_then(toml::Value::as_table_mut)
        && let Some(max_request_bytes) = limits.remove("max_request_bytes")
    {
        http.max_request_bytes = max_request_bytes.try_into()?;
    }
    let config: ServingEngineConfig = value.try_into()?;
    config.validate()?;
    Ok((config, http))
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
                    Some(Command::Licenses) => {
                        assert_eq!(command, "licenses");
                    }
                    None => panic!("explicit command must not select default serving"),
                }
            }
        }
    }

    #[test]
    fn cli_toml_separates_http_settings_from_typed_task_limits() {
        let (engine, http) = parse_config(
            r#"
    bind = "127.0.0.1:9000"
    api_key_env = "OPT_SERVE_API_KEY"
    [limits]
    max_request_bytes = 1024
    max_batch_items = 8
    cpu_workers = 1
    [limits.input]
    max_text_bytes = 4096
    "#,
        )
        .unwrap();
        assert_eq!(http.bind, "127.0.0.1:9000".parse().unwrap());
        assert_eq!(http.api_key_env.as_deref(), Some("OPT_SERVE_API_KEY"));
        assert_eq!(http.max_request_bytes, 1024);
        assert_eq!(engine.limits.input.max_text_bytes, 4096);
        assert_eq!(engine.limits.max_batch_items, 8);
    }

    #[test]
    fn cli_http_defaults_and_input_defaults_are_independent() {
        let (engine, http) = parse_config("").unwrap();
        assert_eq!(http.bind, HttpServerConfig::default().bind);
        assert_eq!(
            http.max_request_bytes,
            HttpServerConfig::default().max_request_bytes
        );
        assert_eq!(
            engine.limits.input.max_text_bytes,
            ServingEngineConfig::default().limits.input.max_text_bytes
        );
        assert!(toml::from_str::<ServingEngineConfig>("bind = '127.0.0.1:9000'").is_err());
        assert!(
            toml::from_str::<ServingEngineConfig>(
                "[limits]\nmax_request_bytes = 1024\nmax_batch_items = 8\ncpu_workers = 1"
            )
            .is_err()
        );
        assert!(parse_config("unknown_http_setting = 1").is_err());
    }

    #[test]
    fn licenses_command_parses_without_loading_a_configuration() {
        let cli = Cli::try_parse_from(["furiosa-opt-serve", "licenses"]).unwrap();
        assert!(matches!(cli.command, Some(Command::Licenses)));
    }
}
