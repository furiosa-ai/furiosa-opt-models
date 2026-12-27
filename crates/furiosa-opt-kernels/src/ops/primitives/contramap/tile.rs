//! A tile of HBM's rows to or from data memory, its rows named by the tile's own mapping.

use furiosa_opt_std::prelude::*;

use self::axis::{MatchedInner, ReadTile, TileRows, Tiles, WriteTile};
use super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::Tdma;
use crate::tensor::map::ConstMapping;

pub use axis::LeadingAxis;
pub use nested::InnerTile;

mod axis;
mod elem;
mod nested;
mod run;

impl<'a, D, Chips, Cap, Inner, Cluster, Slice, Elem>
    Module<(&'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, usize)>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, usize),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        // A row of HBM's one inner axis is the tile's; a wider one names its elements itself.
        if const { Inner::SIZE == Elem::InnerAxis::SIZE } {
            read::<_, _, _, _, _, _, _, Symbol<MatchedInner<Elem, Inner>>>(device, src, index)
        } else {
            read::<_, _, _, _, _, _, _, Inner>(device, src, index)
        }
    }
}

impl<'a, D, Chips, Cap, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Contramap<HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        let tile = index % const { Tiles::<Cap, Cluster, Slice, Elem, Inner>::SIZE };
        // SAFETY: the tiles' rows are HBM's in order.
        let rows = unsafe {
            dst.view_mut().reshape::<Chips, m![
                { Tiles<Cap, Cluster, Slice, Elem, Inner> },
                { TileRows<Cap, Cluster, Slice, Elem, Inner> },
                { Inner }
            ]>()
        };
        let place = rows.tile::<Tiles<Cap, Cluster, Slice, Elem, Inner>, 1, m![
            { WriteTile<Cap, Cluster, Slice, Elem, Inner> },
            { TileRows<Cap, Cluster, Slice, Elem, Inner> },
            { Inner }
        ]>(tile);
        src.view().to_hbm_view(&mut device.tdma, place);
        dst
    }
}

/// Tile `index` of `src`, the elements `Inner` of a row under the names of `Named`.
fn read<
    D: MaterializableScalar,
    X: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    Named: M,
>(
    device: &mut Device,
    src: &HbmTensor<D, X, Pair<Symbol<Cap>, Inner>>,
    index: usize,
) -> DmTensor<D, X, C, S, E> {
    let tile = index % const { Tiles::<Cap, C, S, E, Inner>::SIZE };
    // SAFETY: the tiles' rows are HBM's in order.
    let rows = unsafe {
        src.view().reshape::<X, m![
            { Tiles<Cap, C, S, E, Inner> },
            { TileRows<Cap, C, S, E, Inner> },
            { Named }
        ]>()
    };
    rows.tile::<Tiles<Cap, C, S, E, Inner>, 1, m![
        { ReadTile<Cap, C, S, E, Inner> },
        { TileRows<Cap, C, S, E, Inner> },
        { Named }
    ]>(tile)
        .to_dm(&mut device.tdma)
}
