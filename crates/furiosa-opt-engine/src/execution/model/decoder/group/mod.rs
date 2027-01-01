//! Loaded decoder-group facade for model loading, cache ownership and steps.

mod cache;
mod draft;
pub(crate) use draft::{DraftProposalError, draft_plan};
mod instance;
mod load;
mod offload;
mod step;

pub use instance::DecoderGroupInstance;
pub use load::{CacheBudget, DecoderGroupLoadPlan};
