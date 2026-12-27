//! Values that specialize attention: how a decode attends each row's history, bidirectional flash
//! tuning, and the capacities a decode launch's work items are compiled for.

use std::marker::ConstParamTy;

/// The bidirectional flash kernel's mass channels and running-maximum update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub enum Flash {
    /// Sixteen mass channels and staged running-maximum updates.
    Standard,
    /// Eight mass channels and a single-pass running-maximum update.
    SinglePass,
}

/// How a decode attends each row's history in the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub enum Strategy {
    /// Over the windows its call's device preparation pages, each window split into shards whose
    /// softmax parts merge.
    Windows,
    /// As the work items its call's host plans, over the whole history.
    Items,
}

/// Waves of each domain of a decode launch's items.
pub(crate) const WAVES: usize = 128;

/// Wide waves of a launch whose 64 rows may each attend the whole 40,960-key history: three wide
/// items of one wave a row.
#[cfg(test)]
pub(crate) const HISTORY_WAVES: usize = 192;

/// Wide item slots, each an item's f32 output and log-sum-exp a merge reads.
pub(crate) const SLOTS: usize = 2048;

/// Wide rows a launch holds, each a merge job.
pub(crate) const DECODES: usize = 1024;

/// Items a merge combines into one row.
pub(crate) const INPUTS: usize = 64;
