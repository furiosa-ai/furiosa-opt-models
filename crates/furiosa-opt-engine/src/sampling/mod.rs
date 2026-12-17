//! Per-request token selection shared by serving frontends.
//!
//! Frontends own admission, scheduling and policy selection. This module applies their
//! normalized transforms to one logit row and owns its request-local RNG and penalty history.

mod error;
mod ids;
mod sampler;
mod types;

pub use error::SamplingError;
pub use ids::RequestId;
pub use sampler::{
    HostLogitsSampler, HostLogitsSamplerSnapshot, SampleResult, SamplerContext, TokenConstraint,
};
pub use types::{LogitsSamplerConfig, MAX_LOGPROB_COUNT};
