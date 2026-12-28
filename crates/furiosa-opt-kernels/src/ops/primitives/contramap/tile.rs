//! Tiled HBM and DM transfers via `Tdma`, with tile row extents resolved from destination mappings.

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::Tdma;
use crate::tensor::map::{ConstMapping, SizeOf};

mod run;

type Tiles<Cap, C, S, E, I> = m![Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })];
type TileRows<Cap, C, S, E, I> =
    m![({ Symbol<TileAxis<Cap, C, S, E, I>> }) % ({ Symbol<TileCount<Cap, C, S, E, I>> })];
type ReadTile<Cap, C, S, E, I> = m![
    Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })
        = 1 # (Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> }))
];
type WriteTile<Cap, C, S, E, I> = m![
    Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> })
        = 1 #{!} (Cap / ({ Symbol<TileCount<Cap, C, S, E, I>> }))
];

/// The leading named axis of a tile's element mapping, and the axis behind it if there is one.
pub trait LeadingAxis: M {
    type Axis: AxisName;
    type InnerAxis: AxisName;
}

/// The axis of a mapping that names none, or no second one.
#[derive(Clone, Debug)]
pub struct NoAxis;

impl AxisName for NoAxis {
    const NAME: Ident = Ident::new("NoAxis");
    const SIZE: usize = 0;
}

impl<const N: usize> LeadingAxis for Broadcast<N> {
    type Axis = NoAxis;
    type InnerAxis = NoAxis;
}

impl<A: AxisName> LeadingAxis for Symbol<A> {
    type Axis = A;
    type InnerAxis = NoAxis;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Modulo<L, F> {
    type Axis = L::Axis;
    type InnerAxis = L::InnerAxis;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Stride<L, F> {
    type Axis = L::Axis;
    type InnerAxis = L::InnerAxis;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Resize<L, F> {
    type Axis = L::Axis;
    type InnerAxis = L::InnerAxis;
}

impl<L: LeadingAxis, F: Count, const KIND: PaddingKind> LeadingAxis for Padding<L, F, KIND> {
    type Axis = L::Axis;
    type InnerAxis = L::InnerAxis;
}

impl<L: LeadingAxis, R: LeadingAxis> LeadingAxis for Pair<L, R> {
    type Axis = L::Axis;
    type InnerAxis = R::Axis;
}

#[derive(Clone, Debug)]
struct MatchedInner<E, I>(PhantomData<(E, I)>);

impl<E: LeadingAxis + 'static, I: M + 'static> AxisName for MatchedInner<E, I> {
    const NAME: Ident = if I::SIZE == E::InnerAxis::SIZE {
        E::InnerAxis::NAME
    } else {
        Ident::new("Inner")
    };
    const SIZE: usize = I::SIZE;
}

#[derive(Clone, Debug)]
struct TileAxis<Cap, C, S, E, I>(PhantomData<(Cap, C, S, E, I)>);

#[derive(Clone, Debug)]
struct TileCount<Cap, C, S, E, I>(PhantomData<(Cap, C, S, E, I)>);

impl<
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for TileAxis<Cap, C, S, E, I>
{
    const NAME: Ident = resolve::<Cap, C, S, E, I>().0;
    const SIZE: usize = resolve::<Cap, C, S, E, I>().1;
}

impl<
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for TileCount<Cap, C, S, E, I>
{
    const NAME: Ident = Ident::new("TileCount");
    const SIZE: usize = {
        let rows = resolve::<Cap, C, S, E, I>().2;
        assert!(
            rows > 0 && Cap::SIZE.is_multiple_of(rows),
            "a tile's rows divide the rows HBM holds"
        );
        rows
    };
}

/// Tile `.0` of `COUNT` rows of the axis below the leading one, across all of that one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InnerTile<const COUNT: usize>(pub usize);

/// Copies tile `.1` of a DM tensor's leading element axis to a tensor of its own in HBM.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StageTile;

/// Writes a DM tensor as tile `.2` of an HBM tensor's leading axis.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct StoreTile;

/// Reads tile `.2` of an HBM tensor's leading axis into the same tile of a DM tensor.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LoadTile;

/// Reads an HBM tensor into tile `.2` of a DM tensor's leading element axis.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LandTile;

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

impl<'a, D, Chips, SrcCluster, SrcSlice, Cap, Inner, DstCluster, DstSlice, DstElem>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
        usize,
    )> for Contramap<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    Cap: AxisName,
    Inner: M,
    DstCluster: M,
    DstSlice: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
            usize,
        ),
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        const {
            assert!(Cap::SIZE > 0, "DM Elem tile axis must have non-zero size");
        }
        let mut dst = DmTensor::new();
        src.view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { Inner }]>(index % Cap::SIZE)
            .to_dm_view(&mut device.tdma, dst.view_mut());
        dst
    }
}

impl<'a, D, Chips, Cluster, Slice, Cap, Inner, SrcCluster, SrcSlice, SrcElem>
    Module<(
        DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    )> for Contramap<DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Cap: AxisName,
    Inner: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(Cap::SIZE > 0, "DM Elem tile axis must have non-zero size");
        }
        src.view().to_dm_view(
            &mut device.tdma,
            dst.view_mut()
                .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Inner }]>(index % Cap::SIZE),
        );
        dst
    }
}

impl<D: MaterializableScalar, Chips: M, C: M, S: M, Cap: AxisName, I: M, E: M>
    Module<(
        &DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, I>>,
        usize,
        &mut HbmTensor<D, Chips, E>,
    )> for StageTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, at, to): (
            &DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, I>>,
            usize,
            &mut HbmTensor<D, Chips, E>,
        ),
    ) -> Self::Output {
        from.view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { I }]>(at)
            .to_hbm_view(&mut device.tdma, to.view_mut());
    }
}

impl<D: MaterializableScalar, Chips: M, C: M, S: M, E: M, Cap: AxisName, I: M>
    Module<(
        &DmTensor<D, Chips, C, S, E>,
        &mut HbmTensor<D, Chips, Pair<Symbol<Cap>, I>>,
        usize,
    )> for StoreTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to, at): (
            &DmTensor<D, Chips, C, S, E>,
            &mut HbmTensor<D, Chips, Pair<Symbol<Cap>, I>>,
            usize,
        ),
    ) -> Self::Output {
        from.view().to_hbm_view(
            &mut device.tdma,
            to.view_mut()
                .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { I }]>(at),
        );
    }
}

impl<D: MaterializableScalar, Chips: M, C: M, S: M, Cap: AxisName, I: M, J: M>
    Module<(
        &HbmTensor<D, Chips, Pair<Symbol<Cap>, I>>,
        &mut DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, J>>,
        usize,
    )> for LoadTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to, at): (
            &HbmTensor<D, Chips, Pair<Symbol<Cap>, I>>,
            &mut DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, J>>,
            usize,
        ),
    ) -> Self::Output {
        from.view()
            .tile::<m![Cap], 1, m![Cap = 1 # Cap, { I }]>(at)
            .to_dm_view(
                &mut device.tdma,
                to.view_mut()
                    .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { J }]>(at),
            );
    }
}

impl<D: MaterializableScalar, Chips: M, C: M, S: M, Cap: AxisName, E: M, J: M>
    Module<(
        &HbmTensor<D, Chips, E>,
        &mut DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, J>>,
        usize,
    )> for LandTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to, at): (
            &HbmTensor<D, Chips, E>,
            &mut DmTensor<D, Chips, C, S, Pair<Symbol<Cap>, J>>,
            usize,
        ),
    ) -> Self::Output {
        from.view().to_dm_view(
            &mut device.tdma,
            to.view_mut()
                .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { J }]>(at),
        );
    }
}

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

const fn resolve<
    Cap: AxisName,
    C: ConstMapping,
    S: ConstMapping,
    E: LeadingAxis + ConstMapping,
    I: ConstMapping,
>() -> (Ident, usize, usize) {
    if E::Axis::SIZE > 1 && !I::MAP.has_axis(type_name::<E::Axis>()) {
        let all = E::MAP.concat(S::MAP).concat(C::MAP);
        let ext = all.axis_extent(type_name::<E::Axis>());
        if ext > 1 && Cap::SIZE.is_multiple_of(ext) {
            return (E::Axis::NAME, E::Axis::SIZE, ext);
        }
        if Cap::SIZE.is_multiple_of(E::Axis::SIZE) {
            return (E::Axis::NAME, E::Axis::SIZE, E::Axis::SIZE);
        }
    }
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.disjoint_axis_dividing(I::MAP, Cap::SIZE) {
        Some(info) => info,
        None => (Ident::new("Tile"), 1, 1),
    }
}
