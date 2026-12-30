//! The diffusion pipelines, one per size.

use super::Candidate;
use crate::checkpoint::config::diffusion::minimax_h3;
use crate::models::diffusion::{Options, minimax_h3::Placed};

/// Every pipeline; `Diffusion` builds the one it holds.
pub(crate) static DIFFUSIONS: &[Candidate<Options, ()>] = &[Candidate {
    architecture: "MiniMaxH3Pipeline",
    size: Placed::SIZE,
    chips: Placed::CHIPS,
    scope: "",
    check: |source, _| minimax_h3::check(source).map(drop),
    calls: (),
}];
