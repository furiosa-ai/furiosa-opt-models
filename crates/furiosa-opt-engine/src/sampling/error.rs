use thiserror::Error;

/// Failure returned by model-independent serving contracts.
#[derive(Debug, Error)]
pub enum SamplingError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("device execution failed: {0}")]
    Device(String),
}
