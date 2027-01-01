//! Parts of tensors that a runtime count, a scratchpad or a chip's own place names.

use furiosa_opt_std::prelude::*;

use super::super::Contramap;
use crate::primitives::Command;
use crate::primitives::hardware::engine::{Prefix, SLICES, Transport};
use crate::tensor::layout::SizeOf;

/// One of the two chips, as both of the source.
type FromTwo<Chips> = m![{ Chips } = 1 # 2];
/// As [`FromTwo`], to write.
type IntoTwo<Chips> = m![{ Chips } = 1 #{!} 2];

/// Tile `.0` on the first chip; the second writes the tile half the axis further, so the two never
/// write one part of memory at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LocalFirst(pub(crate) usize);

/// Loads the first rows into a tensor whose other rows keep their values.
impl<'a, 'b, D: MaterializableScalar, X: M, Source: M, C: M, S: M, E: M, Row: M>
    Command<(
        HbmTensorView<'a, D, X, Source>,
        Prefix<Row>,
        DmTensorViewMut<'b, D, X, C, S, E>,
    )> for Contramap<DmTensor<D, X, C, S, E>, { Transport::Tdma }>
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (source, count, into): (
            HbmTensorView<'a, D, X, Source>,
            Prefix<Row>,
            DmTensorViewMut<'b, D, X, C, S, E>,
        ),
    ) {
        const {
            assert!(
                C::SIZE <= 2 && S::SIZE <= SLICES,
                "DM destination exceeds cluster/slice hardware bounds"
            );
        }
        source.to_dm_prefix::<Row, _, _, _, _>(&mut device.tdma, into, count.0);
    }
}

/// Into scratchpad memory, whose values the device reads as indices.
impl<'a, D: MaterializableScalar, X: M, C: M, S: M, Source: M, Pe: M, E: M>
    Command<DmTensorView<'a, D, X, C, S, Source>>
    for Contramap<SpmTensor<D, X, C, Pe, E>, { Transport::Tdma }>
{
    type Output = SpmTensor<D, X, C, Pe, E>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, D, X, C, S, Source>,
    ) -> Self::Output {
        source.to_spm(&mut device.tdma)
    }
}

/// Writes each chip's part to its own tile of the axis behind `Outer`.
impl<'a, 'b, D, Chips, C, S, Source, Outer, Tile, Inner>
    Command<(
        DmTensorView<'a, D, Chips, C, S, Source>,
        LocalFirst,
        &'b mut HbmTensor<D, Chips, Pair<Outer, Pair<Tile, Inner>>>,
    )> for Contramap<HbmTensor<D, Chips, Pair<Outer, Pair<Tile, Inner>>>, { Transport::Tdma }>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    C: M,
    S: M,
    Source: M,
    Outer: M,
    Tile: M + 'static,
    Inner: M,
{
    type Output = ();

    fn execute(
        self,
        device: &mut Device,
        (source, LocalFirst(index), into): (
            DmTensorView<'a, D, Chips, C, S, Source>,
            LocalFirst,
            &'b mut HbmTensor<D, Chips, Pair<Outer, Pair<Tile, Inner>>>,
        ),
    ) {
        const {
            assert!(
                Chips::SIZE == 2 && Tile::SIZE > 0 && Tile::SIZE.is_multiple_of(2),
                "two chips split an even number of tiles"
            );
        }
        let mut copy = |chip: usize| {
            let tile = (index + chip * const { Tile::SIZE / 2 }) % Tile::SIZE;
            let place = into
                .view_mut()
                .chip_tile::<Chips, 1, IntoTwo<Chips>>(chip)
                .tile::<Tile, 1, m![
                    { Outer },
                    { Tile } = 1 #{!} ({ Symbol<SizeOf<Tile>> }),
                    { Inner }
                ]>(tile);
            source
                .clone()
                .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                .to_hbm_view(&mut device.tdma, place);
        };
        copy(0);
        copy(1);
    }
}
