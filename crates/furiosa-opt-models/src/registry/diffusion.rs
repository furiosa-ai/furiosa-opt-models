//! The diffusion pipelines, one per size, and the checkpoints each serves.

use super::Entry;
use crate::checkpoint::config::diffusion::minimax_h3;
use crate::models::diffusion::{Placed, Program};

/// Every pipeline.
pub(crate) static DIFFUSIONS: &[Entry<Program>] = &[Entry {
    architecture: "MiniMaxH3Pipeline",
    size: "FL2VA",
    chips: Placed::CHIPS,
    scope: "",
    check: |source| minimax_h3::check(source).map(drop),
    quantizes: false,
    program: Placed::OPS,
}];
