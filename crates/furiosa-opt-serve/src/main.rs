use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use clap::{Parser, Subcommand};
use furiosa_opt_engine::{Engine, EngineConfig, EngineError};
use furiosa_opt_serve::{HttpConfig, HttpError, ProcessingConfig, serve};

#[derive(Debug, Parser)]
#[command(
    name = "furiosa-opt-serve",
    version,
    about = "HTTP adapter for opt-models Rust APIs; starts serving by default"
)]
struct Cli {
    #[arg(long, short, global = true, default_value = "furiosa-opt-serve.toml")]
    config: PathBuf,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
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

#[derive(Debug)]
enum CliError {
    Engine(EngineError),
    Http(HttpError),
    HttpAndEngine {
        http: HttpError,
        engine: EngineError,
    },
}

impl From<EngineError> for CliError {
    fn from(error: EngineError) -> Self {
        Self::Engine(error)
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Engine(error) => error.fmt(f),
            Self::Http(error) => error.fmt(f),
            Self::HttpAndEngine { http, engine } => write!(
                f,
                "HTTP server failed: {http}; engine shutdown failed: {engine}"
            ),
        }
    }
}

fn exit_code(error: &CliError) -> i32 {
    let CliError::Engine(error) = error else {
        return 1;
    };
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

async fn run(cli: Cli) -> Result<(), CliError> {
    let config = cli.config;
    match cli.command {
        None => {
            let (config, http, processing) = load_config(&config)?;
            let engine = Arc::new(Engine::new(config).await?);
            let serving = serve(Arc::clone(&engine), http, processing).await;
            let shutdown = engine.shutdown().await;
            match (serving, shutdown) {
                (Ok(()), Ok(())) => Ok(()),
                (Err(server), Ok(())) => Err(CliError::Http(server)),
                (Ok(()), Err(error)) => Err(CliError::Engine(error)),
                (Err(server), Err(shutdown)) => Err(CliError::HttpAndEngine {
                    http: server,
                    engine: shutdown,
                }),
            }
        }
        Some(Command::Inspect { model }) => {
            let (config, _, _) = load_config(&config)?;
            let report = Engine::inspect_config(&config, model.as_deref()).await?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(EngineError::from)?
            );
            Ok(())
        }
    }
}

fn load_config(path: &Path) -> Result<(EngineConfig, HttpConfig, ProcessingConfig), EngineError> {
    parse_config(&std::fs::read_to_string(path)?)
}

// Keep the CLI's existing flat TOML layout while the library separates engine and HTTP settings.
fn parse_config(text: &str) -> Result<(EngineConfig, HttpConfig, ProcessingConfig), EngineError> {
    let mut value: toml::Value = toml::from_str(text)?;
    let processing = ProcessingConfig::take_from_engine_toml(&mut value)?;
    let table = value
        .as_table_mut()
        .ok_or_else(|| EngineError::Config("configuration must be a TOML table".into()))?;
    let defaults = HttpConfig::default();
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
    let http = HttpConfig::new(bind, api_key_env, max_request_bytes)?;
    Ok((config, http, processing))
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
        for arguments in [
            vec![
                "furiosa-opt-serve",
                "--config",
                "custom.toml",
                "inspect",
                "--model",
                "qwen3",
            ],
            vec![
                "furiosa-opt-serve",
                "inspect",
                "--model",
                "qwen3",
                "--config",
                "custom.toml",
            ],
        ] {
            let cli = Cli::try_parse_from(arguments).unwrap();
            assert_eq!(cli.config, PathBuf::from("custom.toml"));
            match cli.command {
                Some(Command::Inspect { model }) => {
                    assert_eq!(model.as_deref(), Some("qwen3"));
                }
                None => panic!("explicit command must not select default serving"),
            }
        }
    }

    #[test]
    fn cli_toml_separates_http_settings_from_typed_task_limits() {
        let (engine, http, processing) = parse_config(
            r#"
    bind = "127.0.0.1:9000"
    api_key_env = "OPT_SERVE_API_KEY"
    [limits]
    max_request_bytes = 1024
    max_batch_items = 8
    [limits.input]
    max_text_bytes = 4096
    max_media_bytes = 8192
    max_decoded_audio_bytes = 16384
    "#,
        )
        .unwrap();
        assert_eq!(http.bind(), "127.0.0.1:9000".parse().unwrap());
        assert_eq!(http.api_key_env(), Some("OPT_SERVE_API_KEY"));
        assert_eq!(http.max_request_bytes(), 1024);
        assert_eq!(processing.input_limits().max_text_bytes, 4096);
        assert_eq!(processing.input_limits().max_media_bytes, 8192);
        assert_eq!(processing.input_limits().max_decoded_audio_bytes, 16384);
        assert_eq!(engine.limits().max_batch_items, 8);
        assert!(processing.models().is_empty());
    }

    #[test]
    fn cli_http_defaults_and_input_defaults_are_independent() {
        let (engine, http, processing) = parse_config("").unwrap();
        assert_eq!(http.bind(), HttpConfig::default().bind());
        assert_eq!(
            http.max_request_bytes(),
            HttpConfig::default().max_request_bytes()
        );
        assert_eq!(
            processing.input_limits().max_text_bytes,
            ProcessingConfig::default().input_limits().max_text_bytes
        );
        assert!(processing.models().is_empty());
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
