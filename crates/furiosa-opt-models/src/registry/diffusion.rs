//! The diffusion pipelines, one per size.

use super::Candidate;
use crate::models::diffusion::minimax_h3::Model;

/// Every pipeline; `Diffusion` builds the one it holds.
pub(crate) const DIFFUSIONS: &[Candidate<()>] = &[Candidate {
    architecture: "MiniMaxH3Pipeline",
    size: Model::SIZE,
    chips: Model::CHIPS,
    // Its documents, which opening reads, say whether the checkpoint holds a pipeline of the size.
    matches: |_| Ok(""),
    serve: (),
}];
