use std::path::PathBuf;

use clap::{Parser, Subcommand};
use furiosa_opt_serve::{BenchmarkPlan, BenchmarkWorkload, ServeConfig, ServeEngine, ServeError};

#[derive(Debug, Parser)]
#[command(
    name = "furiosa-opt-serve",
    version,
    about = "Serving frontend over opt-engine Rust APIs; starts the server by default"
)]
struct Cli {
    #[arg(long, short, global = true, default_value = "furiosa-opt-serve.toml")]
    config: PathBuf,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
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
            let report = engine.benchmark(plan).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Some(Command::Inspect { model }) => {
            let config = ServeConfig::load(&config)?;
            let report = ServeEngine::inspect_config(&config, model.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
    }
}
