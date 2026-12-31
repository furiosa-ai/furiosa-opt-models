//! The diffusion pipelines, one per size, and the checkpoints each serves.

use super::Entry;
use crate::checkpoint::config::diffusion::minimax_h3;
use crate::models::diffusion::{Options, Placed, Program};

/// Every pipeline.
pub(crate) static DIFFUSIONS: &[Entry<Options, Program>] = &[Entry {
    architecture: "MiniMaxH3Pipeline",
    size: "FL2VA",
    chips: Placed::CHIPS,
    scope: "",
    check: |source, _| minimax_h3::check(source).map(drop),
    program: Placed::OPS,
}];
