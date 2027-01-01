use thiserror::Error;

pub type Result<T, E = EngineError> = std::result::Result<T, E>;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("unsupported operation: {0}")]
    Unsupported(String),
    #[error("capacity limit reached: {0}")]
    Capacity(String),
    #[error("request exceeds the configured size limit: {0}")]
    RequestTooLarge(String),
    #[error("request timed out")]
    Timeout,
    #[error("request was cancelled")]
    Cancelled,
    #[error("model is unavailable: {0}")]
    ModelUnavailable(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("device execution failed: {0}")]
    Device(String),
    #[error("transport failed: {0}")]
    Transport(String),
    #[error("configuration error: {0}")]
    Config(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("TOML error: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<furiosa_opt_std::Error> for EngineError {
    fn from(error: furiosa_opt_std::Error) -> Self {
        Self::Device(error.to_string())
    }
}

impl From<furiosa_opt_models::Error> for EngineError {
    fn from(error: furiosa_opt_models::Error) -> Self {
        match error {
            furiosa_opt_models::Error::InvalidInput(reason) => Self::InvalidRequest(reason),
            furiosa_opt_models::Error::Unsupported { name, reason } => {
                Self::Unsupported(format!("{name}: {reason}"))
            }
            furiosa_opt_models::Error::OutOfMemory(reason) => Self::Capacity(reason),
            furiosa_opt_models::Error::Device(source) => Self::Device(source.to_string()),
            furiosa_opt_models::Error::Missing(_)
            | furiosa_opt_models::Error::Unexpected(_)
            | furiosa_opt_models::Error::InvalidData { .. } => {
                Self::Config(format!("invalid model checkpoint: {error}"))
            }
            furiosa_opt_models::Error::AfterAccept(source) => Self::Device(format!(
                "decoder launch was accepted before output handling failed: {source}"
            )),
            furiosa_opt_models::Error::Internal(reason) => Self::Internal(reason),
            furiosa_opt_models::Error::Io(source) => Self::Io(source),
            error => Self::Internal(format!("model operation failed: {error}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_checkpoint_errors_are_configuration_errors() {
        for error in [
            furiosa_opt_models::Error::Missing(vec!["config.json:model_type".into()]),
            furiosa_opt_models::Error::Unexpected(vec!["unused.json".into()]),
            furiosa_opt_models::Error::InvalidData {
                name: "config.json:vocab_size".into(),
                reason: "expected an integer".into(),
            },
        ] {
            assert!(matches!(EngineError::from(error), EngineError::Config(_)));
        }
    }
}
