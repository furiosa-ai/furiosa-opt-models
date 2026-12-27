//! A tile of rows that HBM holds below or above another tiled axis.

use furiosa_opt_std::prelude::*;

use super::axis::{LeadingAxis, ReadTile, TileCount, TileRows, Tiles, WriteTile};
use super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::Tdma;
use crate::tensor::map::{ConstMapping, SizeOf};

/// Tile `.0` of `COUNT` rows of the axis below the leading one, across all of that one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InnerTile<const COUNT: usize>(pub usize);

impl<'a, D, Chips, Rows, ColTile, ColElem, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
        (usize, usize),
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Contramap<HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Rows: AxisName,
    ColTile: ConstMapping + 'static,
    ColElem: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, (row_tile, col_tile), src): (
            HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
            (usize, usize),
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        type Column<T, E> = Pair<T, E>;
        type Rest<R, C, S, E, T, I> = TileRows<R, C, S, E, Column<T, I>>;
        let row = row_tile
            % const { Tiles::<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>>::SIZE };
        let column = col_tile % ColTile::SIZE;
        // SAFETY: the tiles' rows are HBM's in order.
        let rows = unsafe {
            dst.view_mut().reshape::<Chips, m![
                { Tiles<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>> },
                { Rest<Rows, Cluster, Slice, Elem, ColTile, ColElem> },
                { ColTile },
                { ColElem }
            ]>()
        };
        let place = rows
            .tile::<Tiles<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>>, 1, m![
                { WriteTile<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>> },
                { Rest<Rows, Cluster, Slice, Elem, ColTile, ColElem> },
                { ColTile },
                { ColElem }
            ]>(row)
            .tile::<ColTile, 1, m![
                { WriteTile<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>> },
                { Rest<Rows, Cluster, Slice, Elem, ColTile, ColElem> },
                { ColTile } = 1 #{!} ({ Symbol<SizeOf<ColTile>> }),
                { ColElem }
            ]>(column);
        src.view().to_hbm_view(&mut device.tdma, place);
        dst
    }
}

impl<'a, D, Chips, Rows, ColTile, ColElem, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
        (usize, usize),
    )> for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Rows: AxisName,
    ColTile: ConstMapping + 'static,
    ColElem: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, (row_tile, col_tile)): (
            &'a HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
            (usize, usize),
        ),
    ) -> Self::Output {
        type Column<T, E> = Pair<T, E>;
        type Rest<R, C, S, E, T, I> = TileRows<R, C, S, E, Column<T, I>>;
        check_dm_bounds::<Cluster, Slice>();
        let row = row_tile
            % const { Tiles::<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>>::SIZE };
        let column = col_tile % ColTile::SIZE;
        // SAFETY: the tiles' rows are HBM's in order.
        let rows = unsafe {
            src.view().reshape::<Chips, m![
                { Tiles<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>> },
                { Rest<Rows, Cluster, Slice, Elem, ColTile, ColElem> },
                { ColTile },
                { ColElem }
            ]>()
        };
        rows.tile::<Tiles<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>>, 1, m![
            { ReadTile<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>> },
            { Rest<Rows, Cluster, Slice, Elem, ColTile, ColElem> },
            { ColTile },
            { ColElem }
        ]>(row)
            .tile::<ColTile, 1, m![
                { ReadTile<Rows, Cluster, Slice, Elem, Column<ColTile, ColElem>> },
                { Rest<Rows, Cluster, Slice, Elem, ColTile, ColElem> },
                { ColTile } = 1 # ({ Symbol<SizeOf<ColTile>> }),
                { ColElem }
            ]>(column)
            .to_dm(&mut device.tdma)
    }
}

impl<'a, D, Chips, ClA, ClB, Outer, Rows, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
        (usize, usize),
    )> for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    ClA: ConstMapping + 'static,
    ClB: Count + 'static,
    Outer: ConstMapping + 'static,
    Rows: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, (outer_idx, row_tile)): (
            &'a HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
            (usize, usize),
        ),
    ) -> Self::Output {
        type Known<A, B, O, I> = Pair<Stride<A, B>, Pair<O, I>>;
        type Rest<R, C, S, E, A, B, O, I> = TileRows<R, C, S, E, Known<A, B, O, I>>;
        check_dm_bounds::<Cluster, Slice>();
        let outer = outer_idx % Outer::SIZE;
        let row = row_tile
            % const { Tiles::<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>::SIZE };
        // SAFETY: the tiles' rows are HBM's in order.
        let rows = unsafe {
            src.view().reshape::<Chips, m![
                { Stride<ClA, ClB> },
                { Outer },
                { Tiles<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>> },
                { Rest<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
                { Inner }
            ]>()
        };
        rows.tile::<Outer, 1, m![
            { Stride<ClA, ClB> },
            { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
            { Tiles<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>> },
            { Rest<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
            { Inner }
        ]>(outer)
            .tile::<Tiles<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>, 1, m![
                { Stride<ClA, ClB> },
                { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
                { ReadTile<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>> },
                { Rest<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
                { Inner }
            ]>(row)
            .to_dm(&mut device.tdma)
    }
}

impl<'a, const COUNT: usize, D, Chips, Outer, Rows, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>,
        InnerTile<COUNT>,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Contramap<HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Outer: AxisName,
    Rows: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, InnerTile(row_tile), src): (
            HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>,
            InnerTile<COUNT>,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        type Known<O, I> = Pair<Symbol<O>, I>;
        const {
            assert!(
                TileCount::<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>::SIZE == COUNT,
                "an inner tile's COUNT is the rows its tile holds"
            );
        }
        let row = row_tile % const { Rows::SIZE / COUNT };
        // SAFETY: the tiles' rows are HBM's in order.
        let rows = unsafe {
            dst.view_mut().reshape::<Chips, m![
                Outer,
                { Tiles<Rows, Cluster, Slice, Elem, Known<Outer, Inner>> },
                { TileRows<Rows, Cluster, Slice, Elem, Known<Outer, Inner>> },
                { Inner }
            ]>()
        };
        let place = rows.tile::<Tiles<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>, 1, m![
            Outer,
            { WriteTile<Rows, Cluster, Slice, Elem, Known<Outer, Inner>> },
            { TileRows<Rows, Cluster, Slice, Elem, Known<Outer, Inner>> },
            { Inner }
        ]>(row);
        src.view().to_hbm_view(&mut device.tdma, place);
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, Outer, Rows, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>,
        InnerTile<COUNT>,
    )> for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Outer: AxisName,
    Rows: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, InnerTile(row_tile)): (
            &'a HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>,
            InnerTile<COUNT>,
        ),
    ) -> Self::Output {
        type Known<O, I> = Pair<Symbol<O>, I>;
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                TileCount::<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>::SIZE == COUNT,
                "an inner tile's COUNT is the rows its tile holds"
            );
        }
        // SAFETY: the tiles' rows are HBM's in order.
        let rows = unsafe {
            src.view().reshape::<Chips, m![
                Outer,
                { Tiles<Rows, Cluster, Slice, Elem, Known<Outer, Inner>> },
                { TileRows<Rows, Cluster, Slice, Elem, Known<Outer, Inner>> },
                { Inner }
            ]>()
        };
        rows.tile::<Tiles<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>, 1, m![
            Outer,
            { ReadTile<Rows, Cluster, Slice, Elem, Known<Outer, Inner>> },
            { TileRows<Rows, Cluster, Slice, Elem, Known<Outer, Inner>> },
            { Inner }
        ]>(row_tile)
            .to_dm(&mut device.tdma)
    }
}
