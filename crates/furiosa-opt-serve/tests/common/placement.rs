//! Select physical test chips from the runtime's installed, visible device set.

use furiosa_opt_std::prelude::Topology;
use furiosa_opt_std::{backend::Npu, runtime::ToPlacements};

pub(crate) fn selected_chips(count: u8) -> Vec<usize> {
    let topology = Topology {
        chips: count,
        pes: 1,
    };
    <Topology as ToPlacements<Npu>>::to_placements(&topology)
        .expect("the installed visible NPU chips can be listed")
        .into_iter()
        .next()
        .expect("the test has enough installed visible NPU chips")
        .chips
        .into_iter()
        .map(usize::from)
        .collect()
}
