//! Shared integration-test inputs scoped to the checkpoint fixtures that consume them.

// Each integration binary uses a subset of these fixture and device helpers.
#![allow(dead_code)]

pub(crate) mod device;
pub(crate) mod gemma4;
pub(crate) mod placement;
pub(crate) mod qwen3;
