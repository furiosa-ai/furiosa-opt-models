//! Serving request identity and validation of greedy-only wire parameters.

mod ids;
mod types;
pub use ids::RequestId;
pub use types::{MAX_LOGPROB_COUNT, SampleResult, SamplingOptions};
