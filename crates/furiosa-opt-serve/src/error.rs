use thiserror::Error;

pub type Result<T, E = ServeError> = std::result::Result<T, E>;

#[derive(Debug, Error)]
pub enum ServeError {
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
    #[error("remote media source failed: {0}")]
    MediaSource(String),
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

impl ServeError {
    #[must_use]
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::InvalidRequest(_) | Self::Unsupported(_) | Self::Config(_) => 2,
            Self::Capacity(_) | Self::RequestTooLarge(_) => 3,
            Self::Timeout => 4,
            Self::Cancelled => 5,
            Self::ModelUnavailable(_) | Self::NotFound(_) => 6,
            Self::Device(_)
            | Self::Transport(_)
            | Self::MediaSource(_)
            | Self::Io(_)
            | Self::Json(_)
            | Self::Toml(_)
            | Self::Internal(_) => 1,
        }
    }

    #[must_use]
    pub const fn http_status(&self) -> axum::http::StatusCode {
        use axum::http::StatusCode;

        match self {
            Self::InvalidRequest(_) => StatusCode::BAD_REQUEST,
            Self::Unsupported(_) => StatusCode::UNPROCESSABLE_ENTITY,
            Self::Capacity(_) => StatusCode::TOO_MANY_REQUESTS,
            Self::RequestTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::Timeout => StatusCode::GATEWAY_TIMEOUT,
            Self::Cancelled => StatusCode::REQUEST_TIMEOUT,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::ModelUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::MediaSource(_) => StatusCode::BAD_GATEWAY,
            Self::Device(_)
            | Self::Transport(_)
            | Self::Config(_)
            | Self::Io(_)
            | Self::Json(_)
            | Self::Toml(_)
            | Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    #[must_use]
    pub const fn api_error_type(&self) -> &'static str {
        match self {
            Self::NotFound(_) => "not_found_error",
            Self::InvalidRequest(_) | Self::Config(_) | Self::Json(_) | Self::Toml(_) => {
                "invalid_request_error"
            }
            Self::Unsupported(_) => "unsupported_operation",
            Self::Capacity(_) => "capacity_error",
            Self::RequestTooLarge(_) => "request_too_large",
            Self::Timeout => "timeout_error",
            Self::Cancelled => "cancelled_error",
            Self::ModelUnavailable(_) => "model_unavailable",
            Self::Device(_)
            | Self::Transport(_)
            | Self::MediaSource(_)
            | Self::Io(_)
            | Self::Internal(_) => "server_error",
        }
    }
}

impl From<furiosa_opt_engine::embedding::EmbeddingError> for ServeError {
    fn from(error: furiosa_opt_engine::embedding::EmbeddingError) -> Self {
        use furiosa_opt_engine::embedding::EmbeddingError;

        match error {
            EmbeddingError::InvalidRequest(message) => Self::InvalidRequest(message),
            EmbeddingError::Device(message) => Self::Device(message),
        }
    }
}

impl From<furiosa_opt_engine::LoadError> for ServeError {
    fn from(error: furiosa_opt_engine::LoadError) -> Self {
        match error {
            furiosa_opt_engine::LoadError::Device { path, source } => {
                Self::Device(format!("{path}: {source}"))
            }
            error => Self::Unsupported(format!("model load: {error}")),
        }
    }
}

impl From<furiosa_opt_engine::sampling::SamplingError> for ServeError {
    fn from(error: furiosa_opt_engine::sampling::SamplingError) -> Self {
        match error {
            furiosa_opt_engine::sampling::SamplingError::InvalidRequest(message) => {
                Self::InvalidRequest(message)
            }
            furiosa_opt_engine::sampling::SamplingError::Device(message) => Self::Device(message),
        }
    }
}
