//! Model-agnostic mixture-of-experts routing and token-to-expert compaction leaves.
//!
//! - [`GroupScoreRouter`]: sigmoid scoring, additive bias, group-limited top-K selection, and
//!   optional score renormalization and scaling.
//! - [`TableRouter`]: deterministic token-ID-to-expert-ID table lookup with configured or
//!   score-normalized weights.
//! - [`RouteDispatch`] and [`Compaction`]: bucket-free token-to-expert compaction switching
//!   between small-batch direct execution and wave-compacted histogram dispatch.

pub use compact::{
    Compaction, DispatchMode, RouteDispatch, RoutePlan, compact_routes, dispatch_mode,
};
pub use group_score::{GroupScoreRouter, NORM_FLOOR, UNIT_SCALE, route_group_score};
pub use table::{TableRouter, route_table};

use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

pub mod compact;
pub mod group_score;
pub mod table;

/// Per-row, per-choice routing tensor with each value in the first word of an eight-byte pair.
pub type RouteSlots<D, Rows, TopK, Chips = Chip> = HbmTensor<D, Chips, m![Rows, TopK, 1 # 2]>;

/// Per-row routing assignments: selected expert IDs and FP32 combine weights in eight-byte pairs.
#[derive(DeviceSend)]
pub struct Routes<Rows: AxisName, TopK: AxisName, Chips: M = Chip> {
    /// Selected global expert IDs, best first, each in the first word of an eight-byte pair.
    pub indices: RouteSlots<i32, Rows, TopK, Chips>,
    /// FP32 routing weights paired with `indices`, each in the first word of an eight-byte pair.
    pub weights: RouteSlots<f32, Rows, TopK, Chips>,
}

impl<Rows: AxisName, TopK: AxisName, Chips: M> Routes<Rows, TopK, Chips> {
    /// Bundles selected expert `indices` and routing `weights` into one routing output.
    pub const fn new(
        indices: RouteSlots<i32, Rows, TopK, Chips>,
        weights: RouteSlots<f32, Rows, TopK, Chips>,
    ) -> Self {
        Self { indices, weights }
    }
}
