//! The diffusion pipelines, one per size.

use super::Candidate;
use crate::checkpoint::config::diffusion::minimax_h3;
use crate::models::diffusion::{Options, minimax_h3::Model};

/// Every pipeline; `Diffusion` builds the one it holds.
pub(crate) static DIFFUSIONS: &[Candidate<Options, ()>] = &[Candidate {
    architecture: "MiniMaxH3Pipeline",
    size: Model::SIZE,
    chips: Model::CHIPS,
    scope: "",
    check: |source, _| minimax_h3::check(source).map(drop),
    calls: (),
}];
