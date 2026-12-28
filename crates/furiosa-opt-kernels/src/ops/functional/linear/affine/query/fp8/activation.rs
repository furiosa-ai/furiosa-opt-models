use super::*;
use crate::Module;
use crate::ops::functional::linear::vector::Quantization;
use crate::ops::primitives::method::{Direct, Sub};
use crate::ops::primitives::{Contramap, Prefix};
use core::marker::PhantomData;

pub(super) type InDm<Hidden, G> =
    DmTensor<bf16, Chip, m![2], m![4, Hidden / 64], m![G, Tile, Hidden % 64]>;
axes![Copies = 64];
type Scales<G> = DmTensor<bf16, Chip, m![2], m![4, Copies], m![G, Tile]>;
type Activation<Hidden, G> = (Input<Hidden, G>, Scales<G>);
/// The quantization of a group's written rows.
type Rows<Hidden, G> = Quantization<
    m![G, Tile, Hidden % 64 / 8],
    m![G, Tile, Hidden % 64 / 4],
    Hidden,
    m![G, Tile],
    m![4, Copies],
    m![G, Tile / 4],
    m![Tile % 4],
>;

/// A group's written rows as E4M3 rows and their BF16 row scales, the first `groups` row groups
/// alone when the group is one tile.
pub(crate) struct Quantize;

impl<'a, Hidden: AxisName, G: Group> Module<(&'a InDm<Hidden, G>, usize)> for Quantize {
    type Output = Activation<Hidden, G>;

    fn forward(
        &self,
        context: &mut Device,
        (input, groups): (&'a InDm<Hidden, G>, usize),
    ) -> Self::Output {
        let mut scales = Scales::<G>::new();
        if const { G::SIZE == 1 } {
            Rows::<Hidden, G>::scales(
                context,
                input.view(),
                (
                    scales.view_mut(),
                    crate::ops::primitives::Prefix::<m![Tile / 8]>::new(groups),
                ),
            )
        } else {
            Rows::<Hidden, G>::scales(context, input.view(), scales.view_mut())
        }
        // SAFETY: the reduction broadcasts each row's scale to every slice of its cluster.
        let broadcast = unsafe {
            scales
                .view()
                .reshape::<Chip, m![2], m![4, Hidden / 64], m![G, Tile]>()
        };
        let scale: VrfTensor<f32, Chip, m![2], m![4, Hidden / 64], m![G, Tile]> =
            Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(context, broadcast);
        let mut quantized = Input::<Hidden, G>::new();
        if const { G::SIZE == 1 } {
            Rows::<Hidden, G>::rows(
                context,
                input.view(),
                &scale,
                (
                    quantized.view_mut(),
                    crate::ops::primitives::Prefix::<m![Tile / 8]>::new(groups),
                ),
            )
        } else {
            Rows::<Hidden, G>::rows(context, input.view(), &scale, quantized.view_mut())
        }
        (quantized, scales)
    }
}

/// Each row's scale, in the slices of its head partition.
pub(crate) struct RowScales<Hidden, Heads>(pub(crate) PhantomData<(Hidden, Heads)>);

impl<'a, Hidden: AxisName, G: Group, Heads: AxisName> Module<&'a Scales<G>>
    for RowScales<Hidden, Heads>
{
    type Output = RowGroups<G, Heads>;

    fn forward(&self, context: &mut Device, scales: &'a Scales<G>) -> Self::Output {
        // SAFETY: the reduction broadcasts each row's scale to every slice of its cluster.
        let broadcast = unsafe {
            scales
                .view()
                .reshape::<Chip, Cluster<Heads>, Slice<Hidden, Heads>, m![G, Tile]>()
        };
        let mut rows = RowGroups::<G, Heads>::new();
        broadcast
            .slice_tile::<m![Hidden / 64], 1, m![Heads % (Heads / 2) / (Heads / 4),
            Heads % (Heads / 4) / (Heads / 8), Hidden / 64 = 1 # 64]>(0)
            .to_dm_view(&mut context.tdma, rows.view_mut());
        rows
    }
}

/// The quantized rows in the TRF of each head partition, the first `groups` row groups alone when
/// the group is one tile.
pub(crate) struct Fill<Heads>(pub(crate) PhantomData<Heads>);

impl<'a, Hidden: AxisName, G: Group, Heads: AxisName> Module<(&'a Input<Hidden, G>, usize)>
    for Fill<Heads>
{
    type Output = Lanes<Hidden, G, Heads>;

    fn forward(
        &self,
        context: &mut Device,
        (input, groups): (&'a Input<Hidden, G>, usize),
    ) -> Self::Output {
        // SAFETY: both head partitions rename replicated coordinates; no activation moves.
        let input = unsafe {
            input
                .view()
                .reshape::<Chip, Cluster<Heads>, Slice<Hidden, Heads>, m![G, Tile, Hidden % 64]>()
        };
        let fill = Contramap::<Self::Output, Direct<Sub>>::new();
        if const { G::SIZE == 1 } {
            fill.forward(context, (input, Prefix::<m![G, Tile / 8]>::new(groups)))
        } else {
            fill.forward(context, input)
        }
    }
}
