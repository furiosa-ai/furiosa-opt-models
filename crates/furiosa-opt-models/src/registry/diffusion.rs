//! The diffusion pipelines, one per size, and the checkpoints each serves.

use super::Entry;
use crate::checkpoint::config::diffusion::minimax_h3;
use crate::models::diffusion::{Ops, Placed};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::Chips;
use furiosa_opt_std::prelude::*;

/// Every pipeline.
pub(crate) static DIFFUSIONS: &[Entry<Ops>] = &[Entry {
    architecture: "MiniMaxH3Pipeline",
    size: "FL2VA",
    chips: Chips::SIZE,
    scope: "",
    check: |source| minimax_h3::check(source).map(drop),
    quantizes: false,
    program: Placed::OPS,
}];
