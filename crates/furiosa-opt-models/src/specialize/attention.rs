//! Values that specialize attention, today's choices: how a decode attends each row's history,
//! and the capacities a decode launch's work items are compiled for; a launch's counts only bound
//! its loops within them.

#![deny(clippy::arbitrary_source_item_ordering)]

use std::marker::ConstParamTy;

use crate::schedule::algebra::Context;
use furiosa_opt_std::prelude::AxisName;

/// How a decode call of a model is compiled today, by the model's size: the rows of a call, the
/// history each row attends, and the envelope one launch of the catalog model is compiled for.
pub trait Decode {
    /// The rows a call runs at most when each attends its whole history as a work item.
    type Rows: AxisName;
    /// The 512-key windows of history a row attends at most: the context the model is compiled
    /// for.
    type Windows: AxisName;
    /// The rows of a launch; a runtime count of them is live.
    type Capacity: AxisName;
    /// The rows attention reads and writes: a chunk's last query tile reaches up to one tile past
    /// the launch's rows.
    type Reach: AxisName;
    /// The prompt chunks of a launch.
    type Sequences: AxisName;
    /// The rotary tiles of a launch's rows.
    type Slots: AxisName;
}

/// The bidirectional flash kernel's mass channels and running-maximum update.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub enum Flash {
    /// Sixteen mass channels and staged running-maximum updates.
    Standard,
    /// Eight mass channels and a single-pass running-maximum update.
    SinglePass,
    /// Eight mass channels and a 1-pass fixed-base softmax (no running maximum or decay).
    FixedBase,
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
pub const WAVES: usize = 128;

/// Wide waves of a launch whose 64 rows may each attend the whole 40,960-key history: three wide
/// items of one wave a row.
pub const HISTORY_WAVES: usize = 192;

/// Wide item slots, each an item's f32 output and log-sum-exp a merge reads.
pub const SLOTS: usize = 2048;

/// Wide rows a launch holds, each a merge job.
pub const DECODES: usize = 1024;

/// Items a merge combines into one row.
pub const INPUTS: usize = 64;

const _: () = {
    assert!(matches!(context(Context::Main), Context::Main));
    assert!(matches!(context(Context::Sub), Context::Sub));
};

#[cfg(test)]
mod tests {
    use super::context;
    use crate::schedule::algebra::Context;

    /// Attention accepts Main and Sub contexts and rejects DMA contexts.
    #[test]
    fn context_accepts_compute_contexts() {
        assert_eq!(context(Context::Main), Context::Main);
        assert_eq!(context(Context::Sub), Context::Sub);
    }

    /// Attention rejects TDMA as a compute context.
    #[test]
    #[should_panic(expected = "attention executes on Main or Sub")]
    fn context_rejects_tdma() {
        let _ = context(Context::Tdma);
    }
}

pub(crate) const fn context(context: Context) -> Context {
    assert!(
        matches!(context, Context::Main | Context::Sub),
        "attention executes on Main or Sub"
    );
    context
}
