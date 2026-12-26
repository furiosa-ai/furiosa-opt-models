//! Device entrypoints of the layer stack: one that keeps every arm for `optimize-visa`, one for
//! the selected [`Plan`], and one for each of its choices flipped.

use furiosa_opt_std::prelude::*;

use super::{
    Capacity, DEPTH, Groups, Layer, Reach, Sequences, Waves, Windows,
    schedule::{self, HiddenHbm, Plan},
};
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::{attention::full::paged, rotary::Rotation};
use crate::tensor::{
    cache::Blocks,
    live::Live,
    memory::{Hbm, Layered},
    parallel::Chip,
    scalar::Value,
};

pub type Stack = Layer<Layered<DEPTH, Hbm>>;
pub type Work = paged::Work<Sequences, KvHeads, Groups, Head, Waves, Windows>;

/// Keeps both arms of every choice: each selector is a launch input.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn capture(
    device: &mut Device,
    stack: &Stack,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, Capacity>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &Work,
    prefetch_weights: &HbmScalar<bool>,
    split_down_input: &HbmScalar<bool>,
    quantize_on_sub: &HbmScalar<bool>,
) -> HiddenHbm {
    let plan = Plan {
        prefetch_weights: device.scope("choice:prefetch_weights", |d| {
            prefetch_weights.to_spm(&mut d.tdma)
        }),
        split_down_input: device.scope("choice:split_down_input", |d| {
            split_down_input.to_spm(&mut d.tdma)
        }),
        quantize_on_sub: device.scope("choice:quantize_on_sub", |d| {
            quantize_on_sub.to_spm(&mut d.tdma)
        }),
    };
    layers(
        device, stack, rows, input, rotation, blocks, slots, work, plan,
    )
}

/// Runs the selected arms.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn selected(
    device: &mut Device,
    stack: &Stack,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, Capacity>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &Work,
) -> HiddenHbm {
    layers(
        device,
        stack,
        rows,
        input,
        rotation,
        blocks,
        slots,
        work,
        Plan::SELECTED,
    )
}

/// Runs the selected arms but for `prefetch_weights`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn flip_prefetch(
    device: &mut Device,
    stack: &Stack,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, Capacity>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &Work,
) -> HiddenHbm {
    layers(
        device,
        stack,
        rows,
        input,
        rotation,
        blocks,
        slots,
        work,
        Plan::FLIP_PREFETCH,
    )
}

/// Runs the selected arms but for `split_down_input`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn flip_split(
    device: &mut Device,
    stack: &Stack,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, Capacity>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &Work,
) -> HiddenHbm {
    layers(
        device,
        stack,
        rows,
        input,
        rotation,
        blocks,
        slots,
        work,
        Plan::FLIP_SPLIT,
    )
}

/// Runs the selected arms but for `quantize_on_sub`.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn flip_quantize(
    device: &mut Device,
    stack: &Stack,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, Capacity>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &Work,
) -> HiddenHbm {
    layers(
        device,
        stack,
        rows,
        input,
        rotation,
        blocks,
        slots,
        work,
        Plan::FLIP_QUANTIZE,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn layers(
    device: &mut Device,
    stack: &Stack,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, Capacity>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &Work,
    plan: Plan,
) -> HiddenHbm {
    let live = Live::<(), Capacity>::read(rows);
    let work = work.read::<Capacity>();
    // The stack updates its rows in place, and a launch may not write its input.
    let mut hidden = HiddenHbm::new();
    input
        .view()
        .to_hbm_view(&mut device.tdma, hidden.view_mut());
    let stride = blocks.tokens.len() / DEPTH;
    let cache = paged::Cache {
        blocks,
        slots,
        rows: live,
        stride,
    };
    schedule::run::<DEPTH>(
        device,
        live.rows(),
        stack,
        hidden,
        &rotation.low,
        &rotation.high,
        cache,
        &work,
        plan,
    )
}
