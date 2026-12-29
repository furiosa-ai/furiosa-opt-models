//! The diffusion pipelines, one per size.

use super::Candidate;
use crate::models::diffusion::{Options, minimax_h3::Model};

/// Every pipeline; `Diffusion` builds the one it holds.
pub(crate) static DIFFUSIONS: &[Candidate<Options, ()>] = &[Candidate {
    architecture: "MiniMaxH3Pipeline",
    size: Model::SIZE,
    chips: Model::CHIPS,
    // Its documents, which opening reads, say whether the checkpoint holds a pipeline of the size.
    scope: "",
    check: |_, _| Ok(()),
    calls: (),
}];
