//! A decoder whose contractions multiply BF16 weights: the layer [`schedule`] and the launch that
//! runs it.
//!
//! - Each model's module includes this one by path, so device code is compiled for that model's
//!   sizes; `super` names its [`Size`], its layers and how their weights reach DM.
//! - Every function that only a device runs is `#[inline]`, or the crate would generate host code for it.

#[path = "entry.rs"]
pub mod entry;
#[path = "schedule.rs"]
pub mod schedule;
#[path = "../serve.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "device code is compiled for one model's sizes at a time"
)]
mod serve;

use furiosa_opt_std::prelude::*;

pub use super::{ForCausalLM, Size};
use super::{HiddenHalf, InterHalf, weights::Stack};
use crate::models::decoder::{
    attention::{Geometry, Head, KvHeads},
    launch,
};
use crate::ops::attention::geometry;
use crate::ops::normalization::RmsNorm;
use crate::specialize::attention::Decode;
use crate::tensor::{form::Weight, parallel::Chip};

pub type Hidden = <Size as Geometry>::Hidden;
pub type Intermediate = <Size as Geometry>::Intermediate;
pub type Groups = <Size as Geometry>::Groups;
pub type QWidth = <Size as Geometry>::Queries;
pub type Capacity = launch::Capacity<Size>;
pub type Reach = <Size as Decode>::Reach;
pub type Sequences = <Size as Decode>::Sequences;
pub type Slots = <Size as Decode>::Slots;
pub type Windows = <Size as Decode>::Windows;
pub type Waves = launch::Waves<Size>;

pub const DEPTH: usize = <Size as Geometry>::LAYERS;
pub const EPSILON: usize = <Size as Geometry>::EPSILON;
pub const SCALE: usize = geometry::scale(Head::SIZE);

pub type ClQ = m![KvHeads / 4];
pub type ClO = m![Hidden / HiddenHalf];
pub type ClInter = m![Intermediate / InterHalf];

pub type Norm<W> = RmsNorm<W, EPSILON, Chip, Weight<m![W], Chip, HbmTensor<bf16, Chip, m![W]>>>;

/// Runs a launch's live `rows` through the layers.
#[allow(clippy::too_many_arguments)]
#[inline]
fn run(
    device: &mut Device,
    rows: usize,
    stack: &Stack<DEPTH>,
    input: schedule::HiddenHbm,
    rot_low: &schedule::RotHbm,
    rot_high: &schedule::RotHbm,
    cache: schedule::LayerCache<'_>,
    work: &schedule::LayerWork<'_>,
) -> schedule::HiddenHbm {
    schedule::run(device, rows, stack, input, rot_low, rot_high, cache, work)
}
