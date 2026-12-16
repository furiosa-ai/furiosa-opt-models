//! Shared sampling and pooled-embedding operations for serving frontends.

mod embedding;
mod error;
mod ids;
mod sampler;
mod types;

pub use embedding::finalize_embedding_rows;
pub use error::ServingError;
pub use ids::RequestId;
pub use sampler::{
    HostLogitsSampler, HostLogitsSamplerSnapshot, SampleResult, SamplerContext, TokenConstraint,
};
pub use types::LogitsSamplerConfig;
