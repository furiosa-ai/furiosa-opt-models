use std::path::PathBuf;

use clap::{Parser, Subcommand};
use furiosa_opt_serve::{BenchmarkPlan, BenchmarkWorkload, ServeConfig, ServeEngine, ServeError};

#[derive(Debug, Parser)]
#[command(
    name = "furiosa-opt-serve",
    version,
    about = "Serving frontend over opt-models Rust APIs; starts the server by default"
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
        std::process::exit(error.exit_code());
    }
}

async fn run(cli: Cli) -> Result<(), ServeError> {
    let config = cli.config;
    match cli.command {
        None => {
            let config = ServeConfig::load(&config)?;
            config.validate_http()?;
            ServeEngine::builder(config).build().await?.serve().await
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
            let config = ServeConfig::load(&config)?;
            let engine = ServeEngine::builder(config).build().await?;
            let report = engine.benchmark(plan).await;
            let shutdown = engine.shutdown().await;
            let report = report?;
            shutdown?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Some(Command::Inspect { model }) => {
            let config = ServeConfig::load(&config)?;
            let report = ServeEngine::inspect_config(&config, model.as_deref()).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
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
}
