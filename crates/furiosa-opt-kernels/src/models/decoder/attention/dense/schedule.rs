//! The layer schedule of BF16 contractions over generic ops, by a launch's rows.
//!
//! - A layer's gate, up and down weights together do not fit DM, so each comes in output tiles.
//! - `super::super` names what a model's weights are: BF16 as stored, or codes restored to it.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::super::{
    DownIn, DownPart, DownTile, GatePad, HeadGain, HeadsIn, HeadsPad, HiddenHalf, InterHalf,
    InterPart, InterTile, KeysIn, KeysPad, MlpIn, OPart, OutputIn, OutputPad, RowsIn, RowsPad,
    normalize_head,
    weights::{
        Apart, Constants, DownWS, GateS, Guest, HeadRows, KeyS, OutputS, QueryOut, QueryS,
        QuerySplit, Stack, apart, apart_from, constants, head_gains, key_register, layer,
        split_heads, stage_down, stage_gate_up, stage_heads, stage_output,
    },
};
use super::{
    Capacity, ClInter, ClO, ClQ, EPSILON, Groups, Hidden, Intermediate, QWidth, Reach, SCALE,
    Sequences, Waves, Windows,
};
use crate::Module;
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::{
    attention::{self, full::paged},
    index::{gather::Gather, scatter::Scatter},
    method::{Direct, Main, Sub, Target, Tdma},
    normalization::RmsNorm,
    pointwise::{Convert, SwiGlu, add::Add},
    rotary::Rotary,
    transfer::Transfer,
};
use crate::tensor::{cache::Layer as Slot, parallel::Chip, scalar::F32};

/// The steps over a tile of rows, for each size of it: a contraction and the copies its registers
/// take cost what the whole tile does.
///
/// A launch's code is one task's at most, which holds two straight layers beside the tiled one; more
/// than 16 rows take the tiled one, whose loops also run once.
#[path = "."]
mod by8 {
    use super::super::super::weights::few as form;
    use furiosa_opt_std::prelude::*;
    axes![RowTile = 8];
    #[path = "rows.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one form, compiled for each tile size"
    )]
    mod rows;
    #[path = "single.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one form, compiled for each tile size"
    )]
    pub mod single;
}
#[path = "."]
mod by16 {
    use super::super::super::weights::many as form;
    use furiosa_opt_std::prelude::*;
    axes![RowTile = 16];
    #[path = "rows.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one form, compiled for each tile size"
    )]
    mod rows;
    #[path = "single.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one form, compiled for each tile size"
    )]
    pub mod single;
}
/// With a slice's inputs [`Wide`](super::super::Wide) rows fill at most one register bank.
#[path = "."]
mod widest {
    pub use super::super::super::Wide as RowTile;
    use super::super::super::weights::many as form;
    #[path = "rows.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one form, compiled for each tile size"
    )]
    mod rows;
    #[path = "tiled.rs"]
    pub mod tiled;
}

/// A layer's projections, in the order a launch holds what restoring their weights reads.
#[derive(Clone, Copy)]
pub enum Kind {
    Query,
    Key,
    Value,
    Output,
    Gate,
    Up,
    Down,
}

pub type HiddenHbm = HbmTensor<bf16, Chip, m![Capacity, Hidden]>;
type ResidualHbm = HbmTensor<f32, Chip, m![Capacity, Hidden]>;
pub type RotHbm = HbmTensor<bf16, Chip, m![Capacity, Head]>;
pub type LayerCache<'a> = paged::Cache<'a, KvHeads, Head, Reach, Capacity>;
pub type LayerWork<'a> =
    paged::Context<'a, Sequences, KvHeads, Groups, Head, Waves, Windows, Capacity>;

type PagedAttn = attention::Attention<PhantomData<(KvHeads, Groups, Head)>, F32<SCALE>>;
type ClRep = m![2];
type QRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Groups, Head]>;
type KvRowsHbm = HbmTensor<bf16, Chip, m![Reach, KvHeads, Head]>;

/// Runs the stack's `L` layers over a launch's live `rows`; the last layer's rows.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn run<const L: usize>(
    device: &mut Device,
    rows: usize,
    stack: &Stack<L>,
    input: HiddenHbm,
    rot_low: &RotHbm,
    rot_high: &RotHbm,
    cache: LayerCache<'_>,
    work: &LayerWork<'_>,
) -> HiddenHbm {
    if rows <= by8::RowTile::SIZE {
        by8::single::run(device, stack, input, rot_low, rot_high, cache, work)
    } else if rows <= by16::RowTile::SIZE {
        by16::single::run(device, stack, input, rot_low, rot_high, cache, work)
    } else {
        widest::tiled::run(device, rows, stack, input, rot_low, rot_high, cache, work)
    }
}
