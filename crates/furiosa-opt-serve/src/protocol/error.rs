use axum::http::StatusCode;

use furiosa_opt_engine::EngineError;

pub(crate) const fn http_status(error: &EngineError) -> StatusCode {
    match error {
        EngineError::InvalidRequest(_) => StatusCode::BAD_REQUEST,
        EngineError::Unsupported(_) => StatusCode::UNPROCESSABLE_ENTITY,
        EngineError::Capacity(_) => StatusCode::TOO_MANY_REQUESTS,
        EngineError::RequestTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
        EngineError::Timeout => StatusCode::GATEWAY_TIMEOUT,
        EngineError::Cancelled => StatusCode::REQUEST_TIMEOUT,
        EngineError::NotFound(_) => StatusCode::NOT_FOUND,
        EngineError::ModelUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        EngineError::Device(_)
        | EngineError::Transport(_)
        | EngineError::Config(_)
        | EngineError::Io(_)
        | EngineError::Json(_)
        | EngineError::Toml(_)
        | EngineError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

pub(crate) const fn error_type(error: &EngineError) -> &'static str {
    match error {
        EngineError::NotFound(_) => "not_found_error",
        EngineError::InvalidRequest(_)
        | EngineError::Config(_)
        | EngineError::Json(_)
        | EngineError::Toml(_) => "invalid_request_error",
        EngineError::Unsupported(_) => "unsupported_operation",
        EngineError::Capacity(_) => "capacity_error",
        EngineError::RequestTooLarge(_) => "request_too_large",
        EngineError::Timeout => "timeout_error",
        EngineError::Cancelled => "cancelled_error",
        EngineError::ModelUnavailable(_) => "model_unavailable",
        EngineError::Device(_)
        | EngineError::Transport(_)
        | EngineError::Io(_)
        | EngineError::Internal(_) => "server_error",
    }
}
