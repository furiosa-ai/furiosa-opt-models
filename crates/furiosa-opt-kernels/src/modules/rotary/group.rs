//! The rotation of a wave group: its coefficient tables landed beside the group's heads.

use super::SplitHalf;
use crate::functional::linear::query;
use crate::functional::linear::query::group::Group;
use crate::functional::linear::query::{Cluster, SpreadCopies, Tile};
use crate::functional::rotary;
use crate::functional::rotary::group::{
    Coefficient, Coefficients, InputHalf, OutputHalf, Registers, Rotation,
};
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// The rotation with its coefficients filled into the register file.
pub(crate) fn load_rotation<Head: AxisName, F: Coefficient>(
    context: &mut Device,
    rotation: &SplitHalf<Head, F>,
) -> SplitHalf<Head, Registers<F::Cluster, F::Slice, F::Half>> {
    SplitHalf {
        frequency: rotary::group::load(context, &rotation.frequency),
        head: PhantomData,
    }
}

/// Writes wave group `group`'s coefficients of a rotation in the slices of the projected
/// queries of `Heads`, the ones their heads leave empty included, `G` waves at a time.
pub(crate) fn land_rotation<
    G: Group,
    Heads: AxisName,
    Head: AxisName,
    S: AxisName,
    Half: AxisName,
>(
    context: &mut Device,
    rotation: &SplitHalf<Head, Rotation<S, Half>>,
    group: usize,
) -> SplitHalf<Head, Coefficients<Cluster<Heads>, query::QuerySlices<G, Heads>, Half>> {
    let copies = contramap::<
        DmTensor<
            bf16,
            Chip,
            Cluster<Heads>,
            query::Reduced<G, Heads, SpreadCopies<G, Heads>>,
            m![OutputHalf, Tile % 8, InputHalf, Half],
        >,
        { Transport::Tdma },
        (),
        _,
    >(context, G::stacked(&rotation.frequency, group));
    SplitHalf {
        // SAFETY: head digits only rename replicated coefficient coordinates, which every
        // copy holds.
        frequency: unsafe { copies.reshape() },
        head: PhantomData,
    }
}

/// The rotation of the keys of `KvHeads`: coefficients written in every slice of the queries,
/// filled into the register file in the slices of the keys.
#[allow(clippy::type_complexity)]
pub(crate) fn load_key_rotation<
    KvHeads: AxisName,
    Head: AxisName,
    G: Group,
    QueryHeads: AxisName,
    Half: AxisName,
>(
    context: &mut Device,
    coefficients: &SplitHalf<
        Head,
        Coefficients<Cluster<QueryHeads>, query::QuerySlices<G, QueryHeads>, Half>,
    >,
) -> SplitHalf<Head, Registers<Cluster<KvHeads>, query::PairSlices<G, KvHeads>, Half>> {
    // SAFETY: query head digits replicate coefficients, which every query slice holds, the
    // ones the queries leave empty included; key row digits occupy the same slices.
    let frequency = unsafe {
        coefficients.frequency.view().reshape::<
            Chip,
            Cluster<KvHeads>,
            query::PairSlices<G, KvHeads>,
            m![OutputHalf, Tile % 8, InputHalf, Half],
        >()
    };
    load_rotation(
        context,
        &SplitHalf::<Head, _> {
            frequency,
            head: PhantomData,
        },
    )
}
