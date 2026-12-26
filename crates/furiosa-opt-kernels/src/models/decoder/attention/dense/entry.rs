//! The device entrypoint of the layer stack alone.

use furiosa_opt_std::prelude::*;

use super::{Capacity, DEPTH, Groups, Reach, Sequences, Stack, Waves, Windows, schedule};
use crate::models::decoder::attention::{Head, KvHeads};
use crate::ops::{attention::full::paged, rotary::Rotation};
use crate::tensor::{cache::Blocks, live::Live, parallel::Chip, scalar::Value};

pub type Work = paged::Work<Sequences, KvHeads, Groups, Head, Waves, Windows>;

/// Runs the live `rows` of `input` through every layer.
#[device(chip = 1)]
#[allow(clippy::too_many_arguments)]
pub fn layers(
    device: &mut Device,
    stack: &Stack<DEPTH>,
    rows: &Value,
    input: &schedule::HiddenHbm,
    rotation: &Rotation<Head, Chip, Capacity>,
    blocks: &mut Blocks<KvHeads, Head>,
    slots: &HbmTensor<i32, Chip, m![Reach]>,
    work: &Work,
) -> schedule::HiddenHbm {
    let live = Live::<(), Capacity>::read(rows);
    let work = work.read::<Capacity>();
    // The stack updates its rows in place, and a launch may not write its input.
    let mut hidden = schedule::HiddenHbm::new();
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
    let (low, high) = (&rotation.low, &rotation.high);
    schedule::run(device, live.rows(), stack, hidden, low, high, cache, &work)
}
