//! Tiled and prefix-bounded HBM <-> DM transfers unified directly on [`Transfer`].

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Transfer, check_dm_bounds};
use crate::Module;
use crate::ops::method::Tdma;
use crate::tensor::map::{ConstMap, ConstMapping, SizeOf};
use crate::tensor::scaled::{ScaleFormat, Scaled};

type QuadMarker<A, B, C, D> = PhantomData<fn() -> (A, B, C, D)>;
type QuintMarker<A, B, C, D, E> = PhantomData<fn() -> (A, B, C, D, E)>;
type ReadTile<Cap, Tile, Inner> = m![Cap / Tile = 1 # (Cap / Tile), Tile, { Inner }];
type WriteTile<Cap, Tile, Inner> = m![Cap / Tile = 1 #{!} (Cap / Tile), Tile, { Inner }];

/// Per-chip swizzled tile index: chip `c` writes logical tile `index` to `(index + c * stride) % total`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalFirst<T = usize>(pub T);

/// Selects one cluster from a multi-cluster DM tensor via `cluster_tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterSlice<T = usize>(pub T);

/// Per-chip shard selector: chip `c` extracts tile `c` of a multi-chip HBM axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipShard<T = usize>(pub T);

/// Contiguous `COUNT`-tile sub-range starting at `0..=axis_size - COUNT` along a tiled axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubRange<const COUNT: usize>(pub usize);

/// Row tile `.0` of `COUNT` rows of the axis below the leading one, across all of that one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InnerTile<const COUNT: usize>(pub usize);

/// Extracts the leading named axis and optional trailing axis from a DM element mapping.
pub trait LeadingAxis: M {
    type Axis: AxisName;
    type Factor: M;
    type InnerAxis: AxisName;
    const HAS_INNER: bool;
}

/// Sentinel axis when a [`LeadingAxis`] mapping carries no trailing named inner axis.
#[derive(Clone, Debug)]
pub struct NoInnerAxis;

impl AxisName for NoInnerAxis {
    const NAME: Ident = Ident::new("NoInnerAxis");
    const SIZE: usize = 0;
}

/// Optional trailing named axis used to extract [`LeadingAxis::InnerAxis`] from a `Pair`.
pub trait OptionalAxis: M {
    type Axis: AxisName;
    const PRESENT: bool;
}

impl<const N: usize> OptionalAxis for Broadcast<N> {
    type Axis = NoInnerAxis;
    const PRESENT: bool = false;
}

impl<T: LeadingAxis> OptionalAxis for T {
    type Axis = T::Axis;
    const PRESENT: bool = true;
}

impl<A: AxisName> LeadingAxis for Symbol<A> {
    type Axis = A;
    type Factor = Self;
    type InnerAxis = NoInnerAxis;
    const HAS_INNER: bool = false;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Modulo<L, F> {
    type Axis = L::Axis;
    type Factor = Modulo<L::Factor, F>;
    type InnerAxis = L::InnerAxis;
    const HAS_INNER: bool = L::HAS_INNER;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Stride<L, F> {
    type Axis = L::Axis;
    type Factor = Stride<L::Factor, F>;
    type InnerAxis = L::InnerAxis;
    const HAS_INNER: bool = L::HAS_INNER;
}

impl<L: LeadingAxis, F: Count> LeadingAxis for Resize<L, F> {
    type Axis = L::Axis;
    type Factor = Resize<L::Factor, F>;
    type InnerAxis = L::InnerAxis;
    const HAS_INNER: bool = L::HAS_INNER;
}

impl<L: LeadingAxis, F: Count, const KIND: PaddingKind> LeadingAxis for Padding<L, F, KIND> {
    type Axis = L::Axis;
    type Factor = Padding<L::Factor, F, KIND>;
    type InnerAxis = L::InnerAxis;
    const HAS_INNER: bool = L::HAS_INNER;
}

impl<L: LeadingAxis, R: OptionalAxis> LeadingAxis for Pair<L, R> {
    type Axis = L::Axis;
    type Factor = L::Factor;
    type InnerAxis = R::Axis;
    const HAS_INNER: bool = R::PRESENT;
}

#[derive(Clone, Debug)]
struct HbmTileRows<Cap, SrcElem, Inner>(PhantomData<(Cap, SrcElem, Inner)>);

impl<Cap: AxisName, SrcElem: M + 'static, Inner: M + 'static> AxisName
    for HbmTileRows<Cap, SrcElem, Inner>
{
    const NAME: Ident = Ident::new("HbmTileRows");
    const SIZE: usize = if Inner::SIZE > 0
        && SrcElem::SIZE >= Inner::SIZE
        && SrcElem::SIZE.is_multiple_of(Inner::SIZE)
    {
        SrcElem::SIZE / Inner::SIZE
    } else {
        1
    };
}

struct SubRangeAxis<C, S, E, Known, const COUNT: usize>(QuadMarker<C, S, E, Known>);

impl<C, S, E, Known, const COUNT: usize> Clone for SubRangeAxis<C, S, E, Known, COUNT> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<C, S, E, Known, const COUNT: usize> core::fmt::Debug for SubRangeAxis<C, S, E, Known, COUNT> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SubRangeAxis")
    }
}

impl<
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    Known: ConstMapping + 'static,
    const COUNT: usize,
> AxisName for SubRangeAxis<C, S, E, Known, COUNT>
{
    const NAME: Ident = {
        let all = E::MAP.concat(S::MAP).concat(C::MAP);
        match all.disjoint_axis_dividing(Known::MAP, COUNT) {
            Some((name, _, _)) => name,
            None => Ident::new("SubRange"),
        }
    };
    const SIZE: usize = COUNT;
}

pub(super) struct DisjointTileAxis<C, S, E, I>(QuadMarker<C, S, E, I>);

impl<C, S, E, I> Clone for DisjointTileAxis<C, S, E, I> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<C, S, E, I> core::fmt::Debug for DisjointTileAxis<C, S, E, I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("DisjointTileAxis")
    }
}

impl<
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for DisjointTileAxis<C, S, E, I>
{
    const NAME: Ident = resolve_tile::<C, S, E, I>().0;
    const SIZE: usize = resolve_tile::<C, S, E, I>().1;
}

pub(super) struct DisjointTileRows<C, S, E, I>(QuadMarker<C, S, E, I>);

impl<C, S, E, I> Clone for DisjointTileRows<C, S, E, I> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<C, S, E, I> core::fmt::Debug for DisjointTileRows<C, S, E, I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("DisjointTileRows")
    }
}

impl<
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for DisjointTileRows<C, S, E, I>
{
    const NAME: Ident = Ident::new("DisjointTileRows");
    const SIZE: usize = resolve_tile::<C, S, E, I>().2;
}

struct MatchedInner<E, I>(PhantomData<fn() -> (E, I)>);

impl<E, I> Clone for MatchedInner<E, I> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<E, I> core::fmt::Debug for MatchedInner<E, I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("MatchedInner")
    }
}

impl<E: LeadingAxis + 'static, I: M + 'static> AxisName for MatchedInner<E, I> {
    const NAME: Ident = if E::HAS_INNER && I::SIZE == E::InnerAxis::SIZE {
        E::InnerAxis::NAME
    } else {
        Ident::new("Inner")
    };
    const SIZE: usize = I::SIZE;
}

struct CapTileAxis<Cap, C, S, E, I>(QuintMarker<Cap, C, S, E, I>);

impl<Cap, C, S, E, I> Clone for CapTileAxis<Cap, C, S, E, I> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<Cap, C, S, E, I> core::fmt::Debug for CapTileAxis<Cap, C, S, E, I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CapTileAxis")
    }
}

impl<
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for CapTileAxis<Cap, C, S, E, I>
{
    const NAME: Ident = resolve_cap::<Cap, C, S, E, I>().0;
    const SIZE: usize = resolve_cap::<Cap, C, S, E, I>().1;
}

struct CapTileRows<Cap, C, S, E, I>(QuintMarker<Cap, C, S, E, I>);

impl<Cap, C, S, E, I> Clone for CapTileRows<Cap, C, S, E, I> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<Cap, C, S, E, I> core::fmt::Debug for CapTileRows<Cap, C, S, E, I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("CapTileRows")
    }
}

impl<
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for CapTileRows<Cap, C, S, E, I>
{
    const NAME: Ident = Ident::new("CapTileRows");
    const SIZE: usize = resolve_cap::<Cap, C, S, E, I>().2;
}

struct ExactChunks<Src, C, S, E, const BCAST_CLUSTER: bool>(QuadMarker<Src, C, S, E>);

impl<Src, C, S, E, const BCAST_CLUSTER: bool> Clone for ExactChunks<Src, C, S, E, BCAST_CLUSTER> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<Src, C, S, E, const BCAST_CLUSTER: bool> core::fmt::Debug
    for ExactChunks<Src, C, S, E, BCAST_CLUSTER>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("ExactChunks")
    }
}

impl<
    Src: M + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    const BCAST_CLUSTER: bool,
> AxisName for ExactChunks<Src, C, S, E, BCAST_CLUSTER>
{
    const NAME: Ident = Ident::new("ExactChunks");
    const SIZE: usize = {
        let chunk = if BCAST_CLUSTER {
            S::Live::SIZE * E::Live::SIZE
        } else {
            C::Live::SIZE * S::Live::SIZE * E::Live::SIZE
        };
        if chunk > 0 && Src::SIZE.is_multiple_of(chunk) {
            Src::SIZE / chunk
        } else {
            1
        }
    };
}

type CapTileFactor<Cap, C, S, E, I> = m![
    ({ Symbol<CapTileAxis<Cap, C, S, E, I>> }) % ({ Symbol<CapTileRows<Cap, C, S, E, I>> })
];
type ReadMappedTile<Cap, C, S, E, SrcInner, DstInner> = m![
    Cap / ({ Symbol<CapTileRows<Cap, C, S, E, SrcInner>> })
        = 1 # (Cap / ({ Symbol<CapTileRows<Cap, C, S, E, SrcInner>> })),
    { CapTileFactor<Cap, C, S, E, SrcInner> },
    { DstInner }
];
type WriteMappedTile<Cap, C, S, E, I> = m![
    Cap / ({ Symbol<CapTileRows<Cap, C, S, E, I>> })
        = 1 #{!} (Cap / ({ Symbol<CapTileRows<Cap, C, S, E, I>> })),
    { CapTileFactor<Cap, C, S, E, I> },
    { I }
];

impl<'a, D, Chips, Outer, Inner, Cluster, Slice, Elem>
    Module<(&'a HbmTensor<D, Chips, Pair<Outer, Inner>>, usize)>
    for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
    Outer: ReadPairTile<D, Chips, Inner, Cluster, Slice, Elem, Elem::Axis>,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a HbmTensor<D, Chips, Pair<Outer, Inner>>, usize),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        Outer::read_matched(device, src, index)
    }
}

impl<'a, D, Chips, Cap, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, Tdma>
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
        let view = write_mapped::<D, Chips, Cap, Cluster, Slice, Elem, Inner>(&mut dst, index);
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, D, Chips, A, B, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Stride<A, B>, Inner>>,
        usize,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Stride<A, B>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    A: ConstMapping + 'static,
    B: Count + 'static,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, Pair<Stride<A, B>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            HbmTensor<D, Chips, Pair<Stride<A, B>, Inner>>,
            usize,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        let tile = index % Stride::<A, B>::SIZE;
        let view = dst
            .view_mut()
            .tile::<Stride<A, B>, 1, m![1 #{!} ({ Symbol<SizeOf<Stride<A, B>>> }), { Inner }]>(
                tile,
            );
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, D, X, E, C, S, SrcE> Module<(HbmTensor<D, X, E>, &'a DmTensor<D, X, C, S, SrcE>, usize)>
    for Transfer<HbmTensor<D, X, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    E: LeadingAxis,
    C: M,
    S: M,
    SrcE: M,
{
    type Output = HbmTensor<D, X, E>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, src, prefix): (HbmTensor<D, X, E>, &'a DmTensor<D, X, C, S, SrcE>, usize),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        assert!(
            prefix <= E::Factor::SIZE,
            "HBM prefix {prefix} exceeds live row capacity {}",
            E::Factor::SIZE
        );
        src.view()
            .to_hbm_prefix::<E::Factor, _, _, _>(&mut device.tdma, dst.view_mut(), prefix);
        dst
    }
}

impl<'a, D, X, C, S, E, HbmE> Module<(DmTensor<D, X, C, S, E>, &'a HbmTensor<D, X, HbmE>, usize)>
    for Transfer<DmTensor<D, X, C, S, E>, Tdma>
where
    D: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    E: M,
    HbmE: LeadingAxis,
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, src, prefix): (DmTensor<D, X, C, S, E>, &'a HbmTensor<D, X, HbmE>, usize),
    ) -> Self::Output {
        check_dm_bounds::<C, S>();
        assert!(
            prefix <= HbmE::Factor::SIZE,
            "DM prefix {prefix} exceeds live row capacity {}",
            HbmE::Factor::SIZE
        );
        src.view().to_dm_prefix::<HbmE::Factor, _, _, _, _>(
            &mut device.tdma,
            dst.view_mut(),
            prefix,
        );
        dst
    }
}

impl<
    'a,
    D,
    S,
    Chips,
    HbmCL,
    HbmCR,
    HbmSL,
    HbmSR,
    Cluster,
    Slice,
    Elem,
    ScCluster,
    ScSlice,
    ScElem,
    F,
>
    Module<(
        &'a Scaled<
            HbmTensor<D, Chips, Pair<HbmCL, HbmCR>>,
            HbmTensor<S, Chips, Pair<HbmSL, HbmSR>>,
            F,
        >,
        usize,
    )>
    for Transfer<
        Scaled<
            DmTensor<D, Chips, Cluster, Slice, Elem>,
            DmTensor<S, Chips, ScCluster, ScSlice, ScElem>,
            F,
        >,
        Tdma,
    >
where
    D: MaterializableScalar,
    S: MaterializableScalar,
    Chips: M,
    HbmCR: ConstMapping + 'static,
    HbmSR: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
    ScCluster: ConstMapping + 'static,
    ScSlice: ConstMapping + 'static,
    ScElem: ConstMapping + 'static,
    HbmCL: ReadPairTile<D, Chips, HbmCR, Cluster, Slice, Elem, Elem::Axis>,
    HbmSL: ReadPairTile<S, Chips, HbmSR, ScCluster, ScSlice, ScElem, Elem::Axis>,
    F: ScaleFormat,
{
    type Output = Scaled<
        DmTensor<D, Chips, Cluster, Slice, Elem>,
        DmTensor<S, Chips, ScCluster, ScSlice, ScElem>,
        F,
    >;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a Scaled<
                HbmTensor<D, Chips, Pair<HbmCL, HbmCR>>,
                HbmTensor<S, Chips, Pair<HbmSL, HbmSR>>,
                F,
            >,
            usize,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        check_dm_bounds::<ScCluster, ScSlice>();
        let codes = HbmCL::read(device, &src.codes, index);
        let scales = HbmSL::read(device, &src.scales, index);
        Scaled::new(codes, scales)
    }
}

impl<'a, D, S, Chips, Cap, CInner, SInner, Cluster, Slice, Elem, ScCluster, ScSlice, ScElem, F>
    Module<(
        Scaled<
            HbmTensor<D, Chips, Pair<Symbol<Cap>, CInner>>,
            HbmTensor<S, Chips, Pair<Symbol<Cap>, SInner>>,
            F,
        >,
        usize,
        &'a Scaled<
            DmTensor<D, Chips, Cluster, Slice, Elem>,
            DmTensor<S, Chips, ScCluster, ScSlice, ScElem>,
            F,
        >,
    )>
    for Transfer<
        Scaled<
            HbmTensor<D, Chips, Pair<Symbol<Cap>, CInner>>,
            HbmTensor<S, Chips, Pair<Symbol<Cap>, SInner>>,
            F,
        >,
        Tdma,
    >
where
    D: MaterializableScalar,
    S: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    CInner: M,
    SInner: M,
    Cluster: M,
    Slice: M,
    Elem: LeadingAxis,
    ScCluster: M,
    ScSlice: M,
    ScElem: M,
    F: ScaleFormat,
{
    type Output = Scaled<
        HbmTensor<D, Chips, Pair<Symbol<Cap>, CInner>>,
        HbmTensor<S, Chips, Pair<Symbol<Cap>, SInner>>,
        F,
    >;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            Scaled<
                HbmTensor<D, Chips, Pair<Symbol<Cap>, CInner>>,
                HbmTensor<S, Chips, Pair<Symbol<Cap>, SInner>>,
                F,
            >,
            usize,
            &'a Scaled<
                DmTensor<D, Chips, Cluster, Slice, Elem>,
                DmTensor<S, Chips, ScCluster, ScSlice, ScElem>,
                F,
            >,
        ),
    ) -> Self::Output {
        let c_view = write_tile::<D, Chips, Cap, Elem::Axis, CInner>(&mut dst.codes, index);
        src.codes.view().to_hbm_view(&mut device.tdma, c_view);
        let s_view = write_tile::<S, Chips, Cap, Elem::Axis, SInner>(&mut dst.scales, index);
        src.scales.view().to_hbm_view(&mut device.tdma, s_view);
        dst
    }
}

impl<'a, D, Chips, Rows, ColTile, ColElem, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
        (usize, usize),
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>, Tdma>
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
        type Inner<CT, CE> = Pair<CT, CE>;
        type TileRows<R, C, S, E, CT, CE> = Symbol<CapTileRows<R, C, S, E, Inner<CT, CE>>>;
        const {
            let rows = CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE;
            assert!(
                rows > 0 && Rows::SIZE.is_multiple_of(rows) && ColTile::SIZE > 0,
                "inner-axis HBM tile store requires valid row and column tile extents"
            );
        }
        let r_idx = row_tile
            % const {
                Rows::SIZE
                    / CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE
            };
        let c_idx = col_tile % ColTile::SIZE;
        // SAFETY: Rows divides by TileRows; preserves exact element count and row-major order.
        let view = unsafe {
            dst.view_mut().reshape::<Chips, m![
                Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> }),
                { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                { ColTile },
                { ColElem }
            ]>()
        }
        .tile::<m![Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })], 1, m![
            Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
            { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
            { ColTile },
            { ColElem }
        ]>(r_idx)
        .tile::<ColTile, 1, m![
            Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
            { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
            { ColTile } = 1 #{!} ({ Symbol<SizeOf<ColTile>> }),
            { ColElem }
        ]>(c_idx);
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, D, Chips, Rows, ColTile, ColElem, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
        (usize, usize),
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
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
        type Inner<CT, CE> = Pair<CT, CE>;
        type TileRows<R, C, S, E, CT, CE> = Symbol<CapTileRows<R, C, S, E, Inner<CT, CE>>>;
        check_dm_bounds::<Cluster, Slice>();
        const {
            let rows = CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE;
            assert!(
                rows > 0 && Rows::SIZE.is_multiple_of(rows) && ColTile::SIZE > 0,
                "inner-axis HBM tile load requires valid row and column tile extents"
            );
        }
        let r_idx = row_tile
            % const {
                Rows::SIZE
                    / CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE
            };
        let c_idx = col_tile % ColTile::SIZE;
        // SAFETY: Rows divides by TileRows; preserves exact element count and row-major order.
        unsafe {
            src.view().reshape::<Chips, m![
                Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> }),
                { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                { ColTile },
                { ColElem }
            ]>()
        }
        .tile::<m![Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })], 1, m![
            Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                = 1 # (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
            { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
            { ColTile },
            { ColElem }
        ]>(r_idx)
        .tile::<ColTile, 1, m![
            Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                = 1 # (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
            { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
            { ColTile } = 1 # ({ Symbol<SizeOf<ColTile>> }),
            { ColElem }
        ]>(c_idx)
        .to_dm(&mut device.tdma)
    }
}

impl<'a, D, Chips, ClA, ClB, Outer, Rows, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
        (usize, usize),
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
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
        type Cl<A, B> = Stride<A, B>;
        type Known<A, B, O, I> = Pair<Cl<A, B>, Pair<O, I>>;
        type TileRows<R, C, S, E, A, B, O, I> = Symbol<CapTileRows<R, C, S, E, Known<A, B, O, I>>>;
        type TileFac<R, C, S, E, A, B, O, I> = CapTileFactor<R, C, S, E, Known<A, B, O, I>>;
        check_dm_bounds::<Cluster, Slice>();
        const {
            let rows =
                CapTileRows::<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>::SIZE;
            assert!(
                rows > 0 && Rows::SIZE.is_multiple_of(rows) && Outer::SIZE > 0,
                "cluster-prefixed 2D HBM tile load requires valid outer and row tile extents"
            );
        }
        let o_idx = outer_idx % Outer::SIZE;
        let r_idx = row_tile
            % const {
                Rows::SIZE
                    / CapTileRows::<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>::SIZE
            };
        // SAFETY: Rows divides by TileRows; preserves exact element count and row-major order.
        unsafe {
            src.view().reshape::<Chips, m![
                { Cl<ClA, ClB> },
                { Outer },
                Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> }),
                { TileFac<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
                { Inner }
            ]>()
        }
        .tile::<Outer, 1, m![
            { Cl<ClA, ClB> },
            { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
            Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> }),
            { TileFac<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
            { Inner }
        ]>(o_idx)
        .tile::<
            m![Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> })],
            1,
            m![
                { Cl<ClA, ClB> },
                { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
                Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> })
                    = 1 # (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> })),
                { TileFac<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
                { Inner }
            ],
        >(r_idx)
        .to_dm(&mut device.tdma)
    }
}

impl<'a, D, Chips, ClA, ClB, Outer, Rows, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
        (usize, usize),
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )>
    for Transfer<
        HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
        Tdma,
    >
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
    type Output =
        HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, (outer_idx, row_tile), src): (
            HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
            (usize, usize),
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        type Cl<A, B> = Stride<A, B>;
        type Known<A, B, O, I> = Pair<Cl<A, B>, Pair<O, I>>;
        type TileRows<R, C, S, E, A, B, O, I> = Symbol<CapTileRows<R, C, S, E, Known<A, B, O, I>>>;
        type TileFac<R, C, S, E, A, B, O, I> = CapTileFactor<R, C, S, E, Known<A, B, O, I>>;
        const {
            let rows =
                CapTileRows::<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>::SIZE;
            assert!(
                rows > 0 && Rows::SIZE.is_multiple_of(rows) && Outer::SIZE > 0,
                "cluster-prefixed 2D HBM tile store requires valid outer and row tile extents"
            );
        }
        let o_idx = outer_idx % Outer::SIZE;
        let r_idx = row_tile
            % const {
                Rows::SIZE
                    / CapTileRows::<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>::SIZE
            };
        // SAFETY: Rows divides by TileRows; preserves exact element count and row-major order.
        let view = unsafe {
            dst.view_mut().reshape::<Chips, m![
                { Cl<ClA, ClB> },
                { Outer },
                Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> }),
                { TileFac<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
                { Inner }
            ]>()
        }
        .tile::<Outer, 1, m![
            { Cl<ClA, ClB> },
            { Outer } = 1 #{!} ({ Symbol<SizeOf<Outer>> }),
            Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> }),
            { TileFac<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
            { Inner }
        ]>(o_idx)
        .tile::<
            m![Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> })],
            1,
            m![
                { Cl<ClA, ClB> },
                { Outer } = 1 #{!} ({ Symbol<SizeOf<Outer>> }),
                Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> })
                    = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> })),
                { TileFac<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
                { Inner }
            ],
        >(r_idx);
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, ClA, ClB, Outer, Rows, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
        SubRange<COUNT>,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )>
    for Transfer<
        HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
        Tdma,
    >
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
    type Output =
        HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, SubRange(row_tile), src): (
            HbmTensor<D, Chips, Pair<Stride<ClA, ClB>, Pair<Outer, Pair<Symbol<Rows>, Inner>>>>,
            SubRange<COUNT>,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        type Cl<A, B> = Stride<A, B>;
        type Known<A, B, O, I> = Pair<Cl<A, B>, Pair<O, I>>;
        type TileFac<R, C, S, E, A, B, O, I> = CapTileFactor<R, C, S, E, Known<A, B, O, I>>;
        const {
            assert!(
                COUNT > 0 && Rows::SIZE.is_multiple_of(COUNT),
                "cluster-prefixed row-tile store requires COUNT dividing Rows"
            );
            assert!(
                CapTileRows::<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>::SIZE
                    == COUNT,
                "cluster-prefixed row-tile store COUNT must match DM tile rows"
            );
        }
        let r_idx = row_tile % const { Rows::SIZE / COUNT };
        // SAFETY: Rows divides by COUNT; preserves exact element count and row-major order.
        let view = unsafe {
            dst.view_mut().reshape::<Chips, m![
                { Cl<ClA, ClB> },
                { Outer },
                Rows / ({ Symbol<CapTileRows<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>> }),
                { TileFac<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
                { Inner }
            ]>()
        }
        .tile::<
            m![Rows / ({ Symbol<CapTileRows<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>> })],
            1,
            m![
                { Cl<ClA, ClB> },
                { Outer },
                Rows / ({ Symbol<CapTileRows<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>> })
                    = 1 #{!} (Rows / ({ Symbol<CapTileRows<Rows, Cluster, Slice, Elem, Known<ClA, ClB, Outer, Inner>>> })),
                { TileFac<Rows, Cluster, Slice, Elem, ClA, ClB, Outer, Inner> },
                { Inner }
            ],
        >(r_idx);
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, Outer, Rows, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>,
        InnerTile<COUNT>,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>, Tdma>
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
        type TileFac<R, C, S, E, O, I> = CapTileFactor<R, C, S, E, Known<O, I>>;
        const {
            assert!(
                COUNT > 0 && Rows::SIZE.is_multiple_of(COUNT),
                "row-tile store requires COUNT dividing Rows"
            );
            assert!(
                CapTileRows::<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>::SIZE == COUNT,
                "row-tile store COUNT must match DM tile rows"
            );
        }
        let r_idx = row_tile % const { Rows::SIZE / COUNT };
        // SAFETY: Rows divides by COUNT; preserves exact element count and row-major order.
        let view = unsafe {
            dst.view_mut().reshape::<Chips, m![
                Outer,
                Rows / ({ Symbol<CapTileRows<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>> }),
                { TileFac<Rows, Cluster, Slice, Elem, Outer, Inner> },
                { Inner }
            ]>()
        }
        .tile::<
            m![Rows / ({ Symbol<CapTileRows<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>> })],
            1,
            m![
                Outer,
                Rows / ({ Symbol<CapTileRows<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>> })
                    = 1 #{!} (Rows / ({ Symbol<CapTileRows<Rows, Cluster, Slice, Elem, Known<Outer, Inner>>> })),
                { TileFac<Rows, Cluster, Slice, Elem, Outer, Inner> },
                { Inner }
            ],
        >(r_idx);
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, Outer, Rows, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Symbol<Outer>, Pair<Symbol<Rows>, Inner>>>,
        InnerTile<COUNT>,
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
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
        type TileRows<R, C, S, E, O, I> = Symbol<CapTileRows<R, C, S, E, Pair<O, I>>>;
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                COUNT > 0
                    && Rows::SIZE.is_multiple_of(COUNT)
                    && CapTileRows::<Rows, Cluster, Slice, Elem, Pair<Symbol<Outer>, Inner>>::SIZE
                        == COUNT,
                "row-tile load COUNT must divide Rows and match the DM tile rows"
            );
        }
        // SAFETY: Rows divides by COUNT; preserves exact element count and row-major order.
        unsafe {
            src.view().reshape::<Chips, m![
                Outer,
                Rows / ({ TileRows<Rows, Cluster, Slice, Elem, Symbol<Outer>, Inner> }),
                { CapTileFactor<Rows, Cluster, Slice, Elem, Pair<Symbol<Outer>, Inner>> },
                { Inner }
            ]>()
        }
        .tile::<m![Rows / ({ TileRows<Rows, Cluster, Slice, Elem, Symbol<Outer>, Inner> })], 1, m![
            Outer,
            Rows / ({ TileRows<Rows, Cluster, Slice, Elem, Symbol<Outer>, Inner> })
                = 1 # (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, Symbol<Outer>, Inner> })),
            { CapTileFactor<Rows, Cluster, Slice, Elem, Pair<Symbol<Outer>, Inner>> },
            { Inner }
        ]>(row_tile)
        .to_dm(&mut device.tdma)
    }
}

impl<'a, D, Chips, Cap, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        LocalFirst,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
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
        (mut dst, LocalFirst(index), src): (
            HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
            LocalFirst,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        type TileRows<Cap, C, S, E, I> = Symbol<CapTileRows<Cap, C, S, E, I>>;
        const {
            let rows = CapTileRows::<Cap, Cluster, Slice, Elem, Inner>::SIZE;
            assert!(
                rows > 0
                    && Cap::SIZE.is_multiple_of(rows)
                    && Chips::SIZE > 0
                    && (Cap::SIZE / rows).is_multiple_of(Chips::SIZE),
                "LocalFirst tile store requires tile count divisible by chip count"
            );
        }
        let total = const { Cap::SIZE / CapTileRows::<Cap, Cluster, Slice, Elem, Inner>::SIZE };
        let stride = const {
            Cap::SIZE / CapTileRows::<Cap, Cluster, Slice, Elem, Inner>::SIZE / Chips::SIZE
        };
        each_chip::<Chips, _>(&mut dst, |chip, dst| {
            let slot = (index + chip * stride) % total;
            // SAFETY: Cap divides by TileRows; preserves exact element count and row-major order.
            let dst_view = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    Cap / ({ TileRows<Cap, Cluster, Slice, Elem, Inner> }),
                    { CapTileFactor<Cap, Cluster, Slice, Elem, Inner> },
                    { Inner }
                ]>()
            }
            .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>>(
                chip,
            )
            .tile::<
                m![Cap / ({ TileRows<Cap, Cluster, Slice, Elem, Inner> })],
                1,
                WriteMappedTile<Cap, Cluster, Slice, Elem, Inner>,
            >(slot);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .to_hbm_view(&mut device.tdma, dst_view);
        });
        dst
    }
}

impl<'a, D, Chips, SrcCluster, Prefix, TileAxis, Suffix, SrcElem, DstCluster, DstSlice, DstElem>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, Pair<Prefix, Pair<TileAxis, Suffix>>, SrcElem>,
        usize,
    )> for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    Prefix: M + 'static,
    TileAxis: M + 'static,
    Suffix: M + 'static,
    SrcElem: M,
    DstCluster: M,
    DstSlice: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, Pair<Prefix, Pair<TileAxis, Suffix>>, SrcElem>,
            usize,
        ),
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        const {
            assert!(
                TileAxis::SIZE > 0,
                "DM slice_tile axis must have non-zero size"
            );
        }
        let mut out = Self::Output::new();
        src.view()
            .slice_tile::<
                TileAxis,
                1,
                m![{ Prefix }, { TileAxis } = 1 # ({ Symbol<SizeOf<TileAxis>> }), { Suffix }],
            >(index % TileAxis::SIZE)
            .to_dm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, DstElem>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
        ClusterSlice,
    )> for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M + 'static,
    SrcSlice: M,
    SrcElem: M,
    DstCluster: M,
    DstSlice: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ClusterSlice(cluster)): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
            ClusterSlice,
        ),
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        const {
            assert!(
                SrcCluster::SIZE > 0,
                "DM cluster_tile axis must have non-zero size"
            );
        }
        let mut out = Self::Output::new();
        src.view()
            .cluster_tile::<
                SrcCluster,
                1,
                m![{ SrcCluster } = 1 # ({ Symbol<SizeOf<SrcCluster>> })],
            >(cluster % SrcCluster::SIZE)
            .to_dm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<'a, D, Chips, Cap, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ClusterSlice,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, Tdma>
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
        (mut dst, index, src, ClusterSlice(cluster)): (
            HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
            ClusterSlice,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Cluster::SIZE > 0,
                "DM cluster_tile axis must have non-zero size"
            );
        }
        let view = write_mapped::<D, Chips, Cap, m![1], Slice, Elem, Inner>(&mut dst, index);
        src.view()
            .cluster_tile::<Cluster, 1, m![{ Cluster } = 1 # ({ Symbol<SizeOf<Cluster>> })]>(
                cluster % Cluster::SIZE,
            )
            .to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, D, Chips, Cluster, Outer, Suffix, Elem, SrcElem>
    Module<(
        DmTensor<D, Chips, Cluster, Pair<Outer, Suffix>, Elem>,
        usize,
        &'a HbmTensor<D, Chips, SrcElem>,
    )> for Transfer<DmTensor<D, Chips, Cluster, Pair<Outer, Suffix>, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: ConstMapping,
    Outer: ConstMapping + 'static,
    Suffix: SliceTileWrite,
    Elem: ElemTileFallback,
    SrcElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Pair<Outer, Suffix>, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            DmTensor<D, Chips, Cluster, Pair<Outer, Suffix>, Elem>,
            usize,
            &'a HbmTensor<D, Chips, SrcElem>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Pair<Outer, Suffix>>();
        Suffix::write_slice(device, &mut dst, index, src);
        dst
    }
}

impl<'a, D, Chips, SrcCluster, SrcSlice, Cap, Inner, DstCluster, DstSlice, DstElem>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
        usize,
    )> for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: NonTripleDmSlice,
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
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>, Tdma>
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

impl<'a, D, Chips, Cluster, Slice, Cap, Inner, SrcElem>
    Module<(
        DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a HbmTensor<D, Chips, SrcElem>,
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: NonTripleSlice,
    Cap: AxisName,
    Inner: M,
    SrcElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a HbmTensor<D, Chips, SrcElem>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(Cap::SIZE > 0, "DM Elem tile axis must have non-zero size");
        }
        let slot = dst
            .view_mut()
            .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Inner }]>(index % Cap::SIZE);
        src.view().to_dm_view(&mut device.tdma, slot);
        dst
    }
}

impl<'a, D, Chips, Cap, Inner, SrcElem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a HbmTensor<D, Chips, SrcElem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    SrcElem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a HbmTensor<D, Chips, SrcElem>,
        ),
    ) -> Self::Output {
        type TileRows<Cap, SrcE, I> = Symbol<HbmTileRows<Cap, SrcE, I>>;
        const {
            let rows = HbmTileRows::<Cap, SrcElem, Inner>::SIZE;
            assert!(
                Inner::SIZE > 0
                    && SrcElem::SIZE.is_multiple_of(Inner::SIZE)
                    && rows > 0
                    && Cap::SIZE.is_multiple_of(rows),
                "HBM->HBM tile write requires source size to be a divisor-aligned multiple of Inner"
            );
        }
        if const { SrcElem::SIZE == Inner::SIZE } {
            let slot = dst
                .view_mut()
                .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Inner }]>(index % Cap::SIZE);
            src.view().to_hbm_view(&mut device.tdma, slot);
        } else {
            let total = const { Cap::SIZE / HbmTileRows::<Cap, SrcElem, Inner>::SIZE };
            // SAFETY: Cap divides by TileRows; preserves exact element count and row-major order.
            let slot = unsafe {
                dst.view_mut().reshape::<Chips, m![
                    Cap / ({ TileRows<Cap, SrcElem, Inner> }),
                    Cap % ({ TileRows<Cap, SrcElem, Inner> }),
                    { Inner }
                ]>()
            }
            .tile::<m![Cap / ({ TileRows<Cap, SrcElem, Inner> })], 1, m![
                Cap / ({ TileRows<Cap, SrcElem, Inner> })
                    = 1 #{!} (Cap / ({ TileRows<Cap, SrcElem, Inner> })),
                Cap % ({ TileRows<Cap, SrcElem, Inner> }),
                { Inner }
            ]>(index % total);
            src.view().to_hbm_view(&mut device.tdma, slot);
        }
        dst
    }
}

impl<'a, D, Chips, Cap, Inner, DstElem>
    Module<(&'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, usize)>
    for Transfer<HbmTensor<D, Chips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, usize),
    ) -> Self::Output {
        type TileRows<Cap, DstE, I> = Symbol<HbmTileRows<Cap, DstE, I>>;
        const {
            let rows = HbmTileRows::<Cap, DstElem, Inner>::SIZE;
            assert!(
                Inner::SIZE > 0
                    && DstElem::SIZE.is_multiple_of(Inner::SIZE)
                    && rows > 0
                    && Cap::SIZE.is_multiple_of(rows),
                "HBM->HBM tile read requires destination size to be a divisor-aligned multiple of Inner"
            );
        }
        let mut out = Self::Output::new();
        if const { DstElem::SIZE == Inner::SIZE } {
            src.view()
                .tile::<m![Cap], 1, m![Cap = 1 # Cap, { Inner }]>(index % Cap::SIZE)
                .to_hbm_view(&mut device.tdma, out.view_mut());
        } else {
            let total = const { Cap::SIZE / HbmTileRows::<Cap, DstElem, Inner>::SIZE };
            // SAFETY: Cap divides by TileRows; preserves exact element count and row-major order.
            unsafe {
                src.view().reshape::<Chips, m![
                    Cap / ({ TileRows<Cap, DstElem, Inner> }),
                    Cap % ({ TileRows<Cap, DstElem, Inner> }),
                    { Inner }
                ]>()
            }
            .tile::<m![Cap / ({ TileRows<Cap, DstElem, Inner> })], 1, m![
                Cap / ({ TileRows<Cap, DstElem, Inner> })
                    = 1 # (Cap / ({ TileRows<Cap, DstElem, Inner> })),
                Cap % ({ TileRows<Cap, DstElem, Inner> }),
                { Inner }
            ]>(index % total)
            .to_hbm_view(&mut device.tdma, out.view_mut());
        }
        out
    }
}

impl<'a, D, Chips, Outer, ShardAxis, Inner, DstElem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Outer, Pair<ShardAxis, Inner>>>,
        ChipShard<usize>,
    )> for Transfer<HbmTensor<D, Chips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    Outer: M + 'static,
    ShardAxis: M + 'static,
    Inner: M + 'static,
    DstElem: M,
{
    type Output = HbmTensor<D, Chips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ChipShard(outer_idx)): (
            &'a HbmTensor<D, Chips, Pair<Outer, Pair<ShardAxis, Inner>>>,
            ChipShard<usize>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Outer::SIZE > 0 && ShardAxis::SIZE == Chips::SIZE && DstElem::SIZE == Inner::SIZE,
                "ChipShard requires ShardAxis::SIZE == Chips::SIZE and DstElem::SIZE == Inner::SIZE"
            );
        }
        let mut out = Self::Output::new();
        let outer = outer_idx % Outer::SIZE;
        each_chip::<Chips, _>(&mut out, |chip, dst| {
            let dst_view = dst.view_mut().chip_tile::<Chips, 1, Padding<
                Identity,
                Symbol<SizeOf<Chips>>,
                { PaddingKind::Bottom },
            >>(chip);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .tile::<Outer, 1, m![
                    { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
                    { ShardAxis },
                    { Inner }
                ]>(outer)
                .tile::<ShardAxis, 1, m![
                    { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
                    { ShardAxis } = 1 # ({ Symbol<SizeOf<ShardAxis>> }),
                    { Inner }
                ]>(chip)
                .to_hbm_view(&mut device.tdma, dst_view);
        });
        out
    }
}

impl<'a, D, Chips, ShardAxis, Inner, DstElem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<ShardAxis, Inner>>,
        ChipShard<()>,
    )> for Transfer<HbmTensor<D, Chips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    ShardAxis: M + 'static,
    Inner: M + 'static,
    DstElem: M,
{
    type Output = HbmTensor<D, Chips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ChipShard(())): (
            &'a HbmTensor<D, Chips, Pair<ShardAxis, Inner>>,
            ChipShard<()>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                ShardAxis::SIZE == Chips::SIZE && DstElem::SIZE == Inner::SIZE,
                "ChipShard requires ShardAxis::SIZE == Chips::SIZE and DstElem::SIZE == Inner::SIZE"
            );
        }
        let mut out = Self::Output::new();
        each_chip::<Chips, _>(&mut out, |chip, dst| {
            let dst_view = dst.view_mut().chip_tile::<Chips, 1, Padding<
                Identity,
                Symbol<SizeOf<Chips>>,
                { PaddingKind::Bottom },
            >>(chip);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .tile::<ShardAxis, 1, m![
                    { ShardAxis } = 1 # ({ Symbol<SizeOf<ShardAxis>> }),
                    { Inner }
                ]>(chip)
                .to_hbm_view(&mut device.tdma, dst_view);
        });
        out
    }
}

impl<'a, D, Chips, Outer, ShardAxis, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Outer, Pair<ShardAxis, Inner>>>,
        ChipShard<usize>,
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    Outer: M + 'static,
    ShardAxis: M + 'static,
    Inner: M + 'static,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ChipShard(outer_idx)): (
            &'a HbmTensor<D, Chips, Pair<Outer, Pair<ShardAxis, Inner>>>,
            ChipShard<usize>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                Outer::SIZE > 0 && ShardAxis::SIZE == Chips::SIZE,
                "ChipShard DM load requires Outer > 0 and ShardAxis::SIZE == Chips::SIZE"
            );
        }
        let mut out = Self::Output::new();
        let outer = outer_idx % Outer::SIZE;
        each_chip::<Chips, _>(&mut out, |chip, dst| {
            let dst_view = dst.view_mut().chip_tile::<Chips, 1, Padding<
                Identity,
                Symbol<SizeOf<Chips>>,
                { PaddingKind::Bottom },
            >>(chip);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .tile::<Outer, 1, m![
                    { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
                    { ShardAxis },
                    { Inner }
                ]>(outer)
                .tile::<ShardAxis, 1, m![
                    { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
                    { ShardAxis } = 1 # ({ Symbol<SizeOf<ShardAxis>> }),
                    { Inner }
                ]>(chip)
                .to_dm_view(&mut device.tdma, dst_view);
        });
        out
    }
}

impl<'a, D, Chips, ShardAxis, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<ShardAxis, Inner>>,
        ChipShard<()>,
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    ShardAxis: M + 'static,
    Inner: M + 'static,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ChipShard(())): (
            &'a HbmTensor<D, Chips, Pair<ShardAxis, Inner>>,
            ChipShard<()>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                ShardAxis::SIZE == Chips::SIZE,
                "ChipShard DM load requires ShardAxis::SIZE == Chips::SIZE"
            );
        }
        let mut out = Self::Output::new();
        each_chip::<Chips, _>(&mut out, |chip, dst| {
            let dst_view = dst.view_mut().chip_tile::<Chips, 1, Padding<
                Identity,
                Symbol<SizeOf<Chips>>,
                { PaddingKind::Bottom },
            >>(chip);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .tile::<ShardAxis, 1, m![
                    { ShardAxis } = 1 # ({ Symbol<SizeOf<ShardAxis>> }),
                    { Inner }
                ]>(chip)
                .to_dm_view(&mut device.tdma, dst_view);
        });
        out
    }
}

impl<'a, D, Chips, ShardAxis, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<ShardAxis, Inner>>,
        ((), ChipShard<()>),
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    ShardAxis: M + 'static,
    Inner: M + 'static,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ((), ChipShard(()))): (
            &'a HbmTensor<D, Chips, Pair<ShardAxis, Inner>>,
            ((), ChipShard<()>),
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                Chips::SIZE == 2 && ShardAxis::SIZE == 2,
                "peer ChipShard DM load requires 2 chips and ShardAxis::SIZE == 2"
            );
        }
        let mut out = Self::Output::new();
        each_chip::<Chips, _>(&mut out, |chip, dst| {
            let dst_view = dst.view_mut().chip_tile::<Chips, 1, Padding<
                Identity,
                Symbol<SizeOf<Chips>>,
                { PaddingKind::Bottom },
            >>(chip);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .tile::<ShardAxis, 1, m![
                    { ShardAxis } = 1 # ({ Symbol<SizeOf<ShardAxis>> }),
                    { Inner }
                ]>(1 - chip)
                .to_dm_view(&mut device.tdma, dst_view);
        });
        out
    }
}

impl<'a, D, Chips, ShardAxis, Outer, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<ShardAxis, Pair<Outer, Inner>>>,
        ((), ChipShard<usize>),
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    ShardAxis: M + 'static,
    Outer: M + 'static,
    Inner: M + 'static,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ((), ChipShard(outer_idx))): (
            &'a HbmTensor<D, Chips, Pair<ShardAxis, Pair<Outer, Inner>>>,
            ((), ChipShard<usize>),
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                Chips::SIZE == 2 && ShardAxis::SIZE == 2 && Outer::SIZE > 0,
                "tiled peer ChipShard DM load requires 2 chips, ShardAxis::SIZE == 2, and Outer > 0"
            );
        }
        let mut out = Self::Output::new();
        let outer = outer_idx % Outer::SIZE;
        each_chip::<Chips, _>(&mut out, |chip, dst| {
            let dst_view = dst.view_mut().chip_tile::<Chips, 1, Padding<
                Identity,
                Symbol<SizeOf<Chips>>,
                { PaddingKind::Bottom },
            >>(chip);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .tile::<ShardAxis, 1, m![
                    { ShardAxis } = 1 # ({ Symbol<SizeOf<ShardAxis>> }),
                    { Outer },
                    { Inner }
                ]>(1 - chip)
                .tile::<Outer, 1, m![
                    { ShardAxis } = 1 # ({ Symbol<SizeOf<ShardAxis>> }),
                    { Outer } = 1 # ({ Symbol<SizeOf<Outer>> }),
                    { Inner }
                ]>(outer)
                .to_dm_view(&mut device.tdma, dst_view);
        });
        out
    }
}

impl<'a, D, Chips, HbmElem, Cluster, Slice, Elem>
    Module<(ChipShard<()>, &'a DmTensor<D, Chips, Cluster, Slice, Elem>)>
    for Transfer<HbmTensor<D, Chips, HbmElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    HbmElem: M + 'static,
    Cluster: M + 'static,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, HbmElem>;

    fn forward(
        &self,
        device: &mut Device,
        (ChipShard(()), src): (ChipShard<()>, &'a DmTensor<D, Chips, Cluster, Slice, Elem>),
    ) -> Self::Output {
        const {
            assert!(
                Chips::SIZE == 2 && Cluster::SIZE == 2,
                "ChipShard DM->HBM write requires 2 chips and 2 clusters"
            );
        }
        let mut dst = Self::Output::new();
        each_chip::<Chips, _>(&mut dst, |chip, out| {
            let dst_view = out.view_mut().chip_tile::<Chips, 1, Padding<
                Identity,
                Symbol<SizeOf<Chips>>,
                { PaddingKind::Bottom },
            >>(chip);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .cluster_tile::<Cluster, 1, Padding<Identity, Symbol<SizeOf<Cluster>>>>(chip)
                .to_hbm_view(&mut device.tdma, dst_view);
        });
        dst
    }
}

impl<'a, D, Chips, Outer, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Outer, Inner>>,
        ChipShard<usize>,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Outer, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    Outer: M + 'static,
    Inner: M + 'static,
    Cluster: M + 'static,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, ChipShard(outer_idx), src): (
            HbmTensor<D, Chips, Pair<Outer, Inner>>,
            ChipShard<usize>,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Chips::SIZE == 2 && Cluster::SIZE == 2 && Outer::SIZE > 0,
                "tiled ChipShard DM->HBM write requires 2 chips, 2 clusters, and Outer > 0"
            );
        }
        let outer = outer_idx % Outer::SIZE;
        each_chip::<Chips, _>(&mut dst, |chip, out| {
            let dst_view = out
                .view_mut()
                .chip_tile::<Chips, 1, Padding<
                    Identity,
                    Symbol<SizeOf<Chips>>,
                    { PaddingKind::Bottom },
                >>(chip)
                .tile::<Outer, 1, m![
                    { Outer } = 1 #{!} ({ Symbol<SizeOf<Outer>> }),
                    { Inner }
                ]>(outer);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .cluster_tile::<Cluster, 1, Padding<Identity, Symbol<SizeOf<Cluster>>>>(chip)
                .to_hbm_view(&mut device.tdma, dst_view);
        });
        dst
    }
}

impl<'a, D, Chips, Outer, TileAxis, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
        ((), LocalFirst),
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    Outer: M + 'static,
    TileAxis: M + 'static,
    Inner: M + 'static,
    Cluster: M + 'static,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, ((), LocalFirst(index)), src): (
            HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
            ((), LocalFirst),
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Chips::SIZE > 0 && TileAxis::SIZE > 0 && TileAxis::SIZE.is_multiple_of(Chips::SIZE),
                "inner-axis LocalFirst store requires TileAxis divisible by Chips::SIZE"
            );
        }
        let stride = const { TileAxis::SIZE / Chips::SIZE };
        each_chip::<Chips, _>(&mut dst, |chip, dst| {
            let slot = (index + chip * stride) % TileAxis::SIZE;
            let dst_view = dst
                .view_mut()
                .chip_tile::<
                    Chips,
                    1,
                    Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>,
                >(chip)
                .tile::<TileAxis, 1, m![
                    { Outer },
                    { TileAxis } = 1 #{!} ({ Symbol<SizeOf<TileAxis>> }),
                    { Inner }
                ]>(slot);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .to_hbm_view(&mut device.tdma, dst_view);
        });
        dst
    }
}

impl<'a, D, Chips, Outer, TileAxis, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
        (LocalFirst, ClusterSlice),
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    Outer: M + 'static,
    TileAxis: M + 'static,
    Inner: M + 'static,
    Cluster: M + 'static,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, (LocalFirst(index), ClusterSlice(cluster)), src): (
            HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
            (LocalFirst, ClusterSlice),
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Cluster::SIZE > 0
                    && Chips::SIZE > 0
                    && TileAxis::SIZE > 0
                    && TileAxis::SIZE.is_multiple_of(Chips::SIZE),
                "inner-axis LocalFirst store requires TileAxis divisible by Chips::SIZE"
            );
        }
        let stride = const { TileAxis::SIZE / Chips::SIZE };
        let cl = cluster % Cluster::SIZE;
        each_chip::<Chips, _>(&mut dst, |chip, dst| {
            let slot = (index + chip * stride) % TileAxis::SIZE;
            let dst_view = dst
                .view_mut()
                .chip_tile::<
                    Chips,
                    1,
                    Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>,
                >(chip)
                .tile::<TileAxis, 1, m![
                    { Outer },
                    { TileAxis } = 1 #{!} ({ Symbol<SizeOf<TileAxis>> }),
                    { Inner }
                ]>(slot);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .cluster_tile::<Cluster, 1, m![{ Cluster } = 1 # ({ Symbol<SizeOf<Cluster>> })]>(cl)
                .to_hbm_view(&mut device.tdma, dst_view);
        });
        dst
    }
}

impl<'a, D, Chips, Outer, TileAxis, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
        (usize, LocalFirst, ClusterSlice),
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    Outer: M + 'static,
    TileAxis: M + 'static,
    Inner: M + 'static,
    Cluster: M + 'static,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, (outer_idx, LocalFirst(index), ClusterSlice(cluster)), src): (
            HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
            (usize, LocalFirst, ClusterSlice),
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Outer::SIZE > 0
                    && Cluster::SIZE > 0
                    && Chips::SIZE > 0
                    && TileAxis::SIZE > 0
                    && TileAxis::SIZE.is_multiple_of(Chips::SIZE),
                "2D inner-axis LocalFirst store requires Outer > 0 and TileAxis divisible by Chips::SIZE"
            );
        }
        let stride = const { TileAxis::SIZE / Chips::SIZE };
        let outer = outer_idx % Outer::SIZE;
        let cl = cluster % Cluster::SIZE;
        each_chip::<Chips, _>(&mut dst, |chip, dst| {
            let slot = (index + chip * stride) % TileAxis::SIZE;
            let dst_view = dst
                .view_mut()
                .chip_tile::<
                    Chips,
                    1,
                    Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>,
                >(chip)
                .tile::<Outer, 1, m![
                    { Outer } = 1 #{!} ({ Symbol<SizeOf<Outer>> }),
                    { TileAxis },
                    { Inner }
                ]>(outer)
                .tile::<TileAxis, 1, m![
                    { Outer } = 1 #{!} ({ Symbol<SizeOf<Outer>> }),
                    { TileAxis } = 1 #{!} ({ Symbol<SizeOf<TileAxis>> }),
                    { Inner }
                ]>(slot);
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .cluster_tile::<Cluster, 1, m![{ Cluster } = 1 # ({ Symbol<SizeOf<Cluster>> })]>(cl)
                .to_hbm_view(&mut device.tdma, dst_view);
        });
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, Rows, ColTile, ColElem, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
        (usize, SubRange<COUNT>),
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>, Tdma>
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
        (mut dst, (row_tile, SubRange(col_start)), src): (
            HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
            (usize, SubRange<COUNT>),
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        type Inner<CT, CE> = Pair<CT, CE>;
        type TileRows<R, C, S, E, CT, CE> = Symbol<CapTileRows<R, C, S, E, Inner<CT, CE>>>;
        type MatchedCol<R, C, S, E, CT, CE, const N: usize> = Symbol<
            SubRangeAxis<C, S, E, m![{ CapTileFactor<R, C, S, E, Inner<CT, CE>> }, { CE }], N>,
        >;
        const {
            let rows = CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE;
            assert!(
                COUNT > 0 && COUNT <= ColTile::SIZE && rows > 0 && Rows::SIZE.is_multiple_of(rows),
                "2D SubRange DM->HBM store requires valid row tile and COUNT <= ColTile::SIZE"
            );
        }
        let col_start = col_start % const { ColTile::SIZE - COUNT + 1 };
        let r_idx = row_tile
            % const {
                Rows::SIZE
                    / CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE
            };
        // SAFETY: Rows divides by TileRows; relabels COUNT sub-range axis to match source DM.
        let view = unsafe {
            dst.view_mut()
                .reshape::<Chips, m![
                    Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> }),
                    { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                    { ColTile },
                    { ColElem }
                ]>()
                .tile::<m![Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })], 1, m![
                    Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                        = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                    { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                    { ColTile },
                    { ColElem }
                ]>(r_idx)
                .tile::<ColTile, COUNT, m![
                    Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                        = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                    { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                    { ColTile } = { COUNT } #{!} ({ Symbol<SizeOf<ColTile>> }),
                    { ColElem }
                ]>(col_start)
                .reshape::<Chips, m![
                    Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                        = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                    { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                    { MatchedCol<Rows, Cluster, Slice, Elem, ColTile, ColElem, COUNT> }
                        #{!} ({ Symbol<SizeOf<ColTile>> }),
                    { ColElem }
                ]>()
        };
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, Rows, ColTile, ColElem, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
        (LocalFirst, SubRange<COUNT>),
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M + 'static,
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
        (mut dst, (LocalFirst(index), SubRange(col_start)), src): (
            HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
            (LocalFirst, SubRange<COUNT>),
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        type Inner<CT, CE> = Pair<CT, CE>;
        type TileRows<R, C, S, E, CT, CE> = Symbol<CapTileRows<R, C, S, E, Inner<CT, CE>>>;
        type MatchedCol<R, C, S, E, CT, CE, const N: usize> = Symbol<
            SubRangeAxis<C, S, E, m![{ CapTileFactor<R, C, S, E, Inner<CT, CE>> }, { CE }], N>,
        >;
        const {
            let rows = CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE;
            assert!(
                COUNT > 0
                    && COUNT <= ColTile::SIZE
                    && rows > 0
                    && Rows::SIZE.is_multiple_of(rows)
                    && Chips::SIZE > 0
                    && (Rows::SIZE / rows).is_multiple_of(Chips::SIZE),
                "2D LocalFirst SubRange DM->HBM store requires row tiles divisible by Chips::SIZE and COUNT <= ColTile::SIZE"
            );
        }
        let col_start = col_start % const { ColTile::SIZE - COUNT + 1 };
        let total = const {
            Rows::SIZE / CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE
        };
        let stride = const {
            Rows::SIZE
                / CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE
                / Chips::SIZE
        };
        each_chip::<Chips, _>(&mut dst, |chip, dst| {
            let slot = (index + chip * stride) % total;
            // SAFETY: Rows divides by TileRows; relabels COUNT sub-range axis to match source DM.
            let view = unsafe {
                dst.view_mut()
                    .reshape::<Chips, m![
                        Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> }),
                        { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                        { ColTile },
                        { ColElem }
                    ]>()
                    .tile::<m![Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })], 1, m![
                        Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                            = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                        { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                        { ColTile },
                        { ColElem }
                    ]>(slot)
                    .tile::<ColTile, COUNT, m![
                        Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                            = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                        { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                        { ColTile } = { COUNT } #{!} ({ Symbol<SizeOf<ColTile>> }),
                        { ColElem }
                    ]>(col_start)
                    .reshape::<Chips, m![
                        Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                            = 1 #{!} (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                        { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                        { MatchedCol<Rows, Cluster, Slice, Elem, ColTile, ColElem, COUNT> }
                            #{!} ({ Symbol<SizeOf<ColTile>> }),
                        { ColElem }
                    ]>()
            }
            .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>>(
                chip,
            );
            src.view()
                .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(chip)
                .to_hbm_view(&mut device.tdma, view);
        });
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, Cap, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        SubRange<COUNT>,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, SubRange(start), src): (
            HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
            SubRange<COUNT>,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                COUNT > 0 && COUNT <= Cap::SIZE,
                "SubRange DM->HBM store requires 0 < COUNT <= Cap::SIZE"
            );
        }
        let start = start % const { Cap::SIZE - COUNT + 1 };
        let view = dst
            .view_mut()
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } #{!} Cap, { Inner }]>(start);
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, Cap, Inner, DstElem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
        SubRange<COUNT>,
    )> for Transfer<HbmTensor<D, Chips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cap: AxisName,
    Inner: M,
    DstElem: M,
{
    type Output = HbmTensor<D, Chips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, SubRange(start)): (
            &'a HbmTensor<D, Chips, Pair<Symbol<Cap>, Inner>>,
            SubRange<COUNT>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                COUNT > 0 && COUNT <= Cap::SIZE,
                "SubRange HBM->HBM read requires 0 < COUNT <= Cap::SIZE"
            );
        }
        let start = start % const { Cap::SIZE - COUNT + 1 };
        let mut out = Self::Output::new();
        src.view()
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } # Cap, { Inner }]>(start)
            .to_hbm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<'a, const COUNT: usize, D, Chips, Outer, TileAxis, Inner, DstElem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
        ((), SubRange<COUNT>),
    )> for Transfer<HbmTensor<D, Chips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Outer: ConstMapping + 'static,
    TileAxis: ConstMapping + 'static,
    Inner: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, Chips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ((), SubRange(start))): (
            &'a HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
            ((), SubRange<COUNT>),
        ),
    ) -> Self::Output {
        type MatchedTile<O, I, DE, const N: usize> =
            Symbol<SubRangeAxis<m![1], m![1], DE, Pair<O, I>, N>>;
        const {
            assert!(
                COUNT > 0 && COUNT <= TileAxis::SIZE,
                "inner SubRange HBM->HBM read requires 0 < COUNT <= TileAxis::SIZE"
            );
        }
        let start = start % const { TileAxis::SIZE - COUNT + 1 };
        let mut out = Self::Output::new();
        let src_tile = src.view().tile::<TileAxis, COUNT, m![
            { Outer },
            { TileAxis } = { COUNT } # ({ Symbol<SizeOf<TileAxis>> }),
            { Inner }
        ]>(start);
        // SAFETY: relabels COUNT sub-range axis to match destination axis name.
        let src_tile = unsafe {
            src_tile.reshape::<Chips, m![
                { Outer },
                { MatchedTile<Outer, Inner, DstElem, COUNT> } # ({ Symbol<SizeOf<TileAxis>> }),
                { Inner }
            ]>()
        };
        src_tile.to_hbm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<'a, const COUNT: usize, D, Chips, Outer, TileAxis, Inner, SrcElem>
    Module<(
        HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
        ((), SubRange<COUNT>),
        &'a HbmTensor<D, Chips, SrcElem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Outer: M + 'static,
    TileAxis: M + 'static,
    Inner: M + 'static,
    SrcElem: M,
{
    type Output = HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, ((), SubRange(start)), src): (
            HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
            ((), SubRange<COUNT>),
            &'a HbmTensor<D, Chips, SrcElem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                COUNT > 0 && COUNT <= TileAxis::SIZE,
                "inner SubRange HBM->HBM write requires 0 < COUNT <= TileAxis::SIZE"
            );
        }
        let start = start % const { TileAxis::SIZE - COUNT + 1 };
        let view = dst.view_mut().tile::<TileAxis, COUNT, m![
            { Outer },
            { TileAxis } = { COUNT } #{!} ({ Symbol<SizeOf<TileAxis>> }),
            { Inner }
        ]>(start);
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, const COUNT: usize, D, Chips, Outer, TileAxis, Inner, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
        ((), SubRange<COUNT>),
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Outer: ConstMapping + 'static,
    TileAxis: ConstMapping + 'static,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ((), SubRange(start))): (
            &'a HbmTensor<D, Chips, Pair<Outer, Pair<TileAxis, Inner>>>,
            ((), SubRange<COUNT>),
        ),
    ) -> Self::Output {
        type MatchedTile<C, S, E, O, I, const N: usize> =
            Symbol<SubRangeAxis<C, S, E, Pair<O, I>, N>>;
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                COUNT > 0 && COUNT <= TileAxis::SIZE,
                "inner SubRange HBM->DM read requires 0 < COUNT <= TileAxis::SIZE"
            );
        }
        let start = start % const { TileAxis::SIZE - COUNT + 1 };
        let mut out = Self::Output::new();
        let src_tile = src.view().tile::<TileAxis, COUNT, m![
            { Outer },
            { TileAxis } = { COUNT } # ({ Symbol<SizeOf<TileAxis>> }),
            { Inner }
        ]>(start);
        if const {
            let all = Elem::MAP.concat(Slice::MAP).concat(Cluster::MAP);
            all.disjoint_axis_dividing(Pair::<Outer, Inner>::MAP, COUNT)
                .is_some()
        } {
            // SAFETY: relabels COUNT sub-range axis to match destination DM axis name.
            let relabeled = unsafe {
                src_tile.reshape::<Chips, m![
                    { Outer },
                    { MatchedTile<Cluster, Slice, Elem, Outer, Inner, COUNT> } # ({ Symbol<SizeOf<TileAxis>> }),
                    { Inner }
                ]>()
            };
            relabeled.to_dm_view(&mut device.tdma, out.view_mut());
        } else {
            src_tile.to_dm_view(&mut device.tdma, out.view_mut());
        }
        out
    }
}

impl<'a, const COUNT: usize, D, Chips, Cluster, Slice, Cap, Inner, SrcElem>
    Module<(
        DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
        SubRange<COUNT>,
        &'a HbmTensor<D, Chips, SrcElem>,
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Cap: AxisName,
    Inner: M,
    SrcElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, SubRange(start), src): (
            DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
            SubRange<COUNT>,
            &'a HbmTensor<D, Chips, SrcElem>,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                COUNT > 0 && COUNT <= Cap::SIZE,
                "SubRange HBM->DM Elem write requires 0 < COUNT <= Cap::SIZE"
            );
        }
        let start = start % const { Cap::SIZE - COUNT + 1 };
        let slot = dst
            .view_mut()
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } #{!} Cap, { Inner }]>(start);
        src.view().to_dm_view(&mut device.tdma, slot);
        dst
    }
}

impl<
    'a,
    const COUNT: usize,
    D,
    Chips,
    SrcCluster,
    SrcSlice,
    Cap,
    Inner,
    DstCluster,
    DstSlice,
    DstElem,
>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
        SubRange<COUNT>,
    )> for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    DstCluster: ConstMapping + 'static,
    DstSlice: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, SubRange(start)): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
            SubRange<COUNT>,
        ),
    ) -> Self::Output {
        type MatchedCap<DC, DS, DE, I, const N: usize> = Symbol<SubRangeAxis<DC, DS, DE, I, N>>;
        check_dm_bounds::<DstCluster, DstSlice>();
        const {
            assert!(
                COUNT > 0 && COUNT <= Cap::SIZE,
                "SubRange DM->DM Elem read requires 0 < COUNT <= Cap::SIZE"
            );
        }
        let start = start % const { Cap::SIZE - COUNT + 1 };
        let mut out = Self::Output::new();
        let src_tile = src
            .view()
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } # Cap, { Inner }]>(start);
        // SAFETY: relabels COUNT sub-range axis to match destination axis name.
        let src_tile = unsafe {
            src_tile.reshape::<Chips, SrcCluster, SrcSlice, m![
                { MatchedCap<DstCluster, DstSlice, DstElem, Inner, COUNT> } # Cap,
                { Inner }
            ]>()
        };
        src_tile.to_dm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<
    'a,
    const COUNT: usize,
    D,
    Chips,
    SrcCluster,
    SrcSlice,
    Outer,
    TileAxis,
    Inner,
    DstCluster,
    DstSlice,
    DstElem,
>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Outer, Pair<TileAxis, Inner>>>,
        ((), SubRange<COUNT>),
    )> for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    Outer: M + 'static,
    TileAxis: M + 'static,
    Inner: M + 'static,
    DstCluster: M,
    DstSlice: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, ((), SubRange(start))): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Outer, Pair<TileAxis, Inner>>>,
            ((), SubRange<COUNT>),
        ),
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        const {
            assert!(
                COUNT > 0 && COUNT <= TileAxis::SIZE,
                "inner SubRange DM->DM Elem read requires 0 < COUNT <= TileAxis::SIZE"
            );
        }
        let start = start % const { TileAxis::SIZE - COUNT + 1 };
        let mut out = Self::Output::new();
        src.view()
            .tile::<TileAxis, COUNT, m![
                { Outer },
                { TileAxis } = { COUNT } # ({ Symbol<SizeOf<TileAxis>> }),
                { Inner }
            ]>(start)
            .to_dm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<
    'a,
    const COUNT: usize,
    D,
    Chips,
    SrcCluster,
    SrcSlice,
    Cap,
    Inner,
    DstCluster,
    DstSlice,
    DstElem,
>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
        (ClusterSlice, SubRange<COUNT>),
    )> for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M + 'static,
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
        (src, (ClusterSlice(cluster), SubRange(start))): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<Symbol<Cap>, Inner>>,
            (ClusterSlice, SubRange<COUNT>),
        ),
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        const {
            assert!(
                SrcCluster::SIZE > 0 && COUNT > 0 && COUNT <= Cap::SIZE,
                "ClusterSlice + SubRange DM->DM read requires valid cluster and COUNT <= Cap::SIZE"
            );
        }
        let start = start % const { Cap::SIZE - COUNT + 1 };
        let mut out = Self::Output::new();
        src.view()
            .cluster_tile::<SrcCluster, 1, m![{ SrcCluster } = 1 # ({ Symbol<SizeOf<SrcCluster>> })]>(
                cluster % SrcCluster::SIZE,
            )
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } # Cap, { Inner }]>(start)
            .to_dm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<'a, const COUNT: usize, D, Chips, Cluster, Slice, Cap, Inner, SrcCluster, SrcSlice, SrcElem>
    Module<(
        DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
        SubRange<COUNT>,
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    SrcCluster: ConstMapping + 'static,
    SrcSlice: ConstMapping + 'static,
    SrcElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, SubRange(start), src): (
            DmTensor<D, Chips, Cluster, Slice, Pair<Symbol<Cap>, Inner>>,
            SubRange<COUNT>,
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
        ),
    ) -> Self::Output {
        type MatchedCap<SC, SS, SE, I, const N: usize> = Symbol<SubRangeAxis<SC, SS, SE, I, N>>;
        check_dm_bounds::<Cluster, Slice>();
        const {
            assert!(
                COUNT > 0 && COUNT <= Cap::SIZE,
                "SubRange DM->DM Elem write requires 0 < COUNT <= Cap::SIZE"
            );
        }
        let start = start % const { Cap::SIZE - COUNT + 1 };
        let slot = dst
            .view_mut()
            .tile::<m![Cap], COUNT, m![Cap = { COUNT } #{!} Cap, { Inner }]>(start);
        // SAFETY: relabels COUNT sub-range axis to match source axis name.
        let slot = unsafe {
            slot.reshape::<Chips, Cluster, Slice, m![
                { MatchedCap<SrcCluster, SrcSlice, SrcElem, Inner, COUNT> } #{!} Cap,
                { Inner }
            ]>()
        };
        src.view().to_dm_view(&mut device.tdma, slot);
        dst
    }
}

impl<
    'a,
    const COUNT: usize,
    D,
    Chips,
    SrcCluster,
    Prefix,
    TileAxis,
    Suffix,
    SrcElem,
    DstCluster,
    DstSlice,
    DstElem,
>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, Pair<Prefix, Pair<TileAxis, Suffix>>, SrcElem>,
        (SubRange<COUNT>, ()),
    )> for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    Prefix: M + 'static,
    TileAxis: M + 'static,
    Suffix: M + 'static,
    SrcElem: M,
    DstCluster: M,
    DstSlice: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, (SubRange(start), ())): (
            &'a DmTensor<D, Chips, SrcCluster, Pair<Prefix, Pair<TileAxis, Suffix>>, SrcElem>,
            (SubRange<COUNT>, ()),
        ),
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        const {
            assert!(
                COUNT > 0 && COUNT <= TileAxis::SIZE,
                "SubRange DM->DM Slice read requires 0 < COUNT <= TileAxis::SIZE"
            );
        }
        let start = start % const { TileAxis::SIZE - COUNT + 1 };
        let mut out = Self::Output::new();
        src.view()
            .slice_tile::<
                TileAxis,
                COUNT,
                m![{ Prefix }, { TileAxis } = { COUNT } # ({ Symbol<SizeOf<TileAxis>> }), { Suffix }],
            >(start)
            .to_dm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<'a, const COUNT: usize, D, Chips, Rows, ColTile, ColElem, Cluster, Slice, Elem>
    Module<(
        &'a HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
        (usize, SubRange<COUNT>),
    )> for Transfer<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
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
        (src, (row_tile, SubRange(col_start))): (
            &'a HbmTensor<D, Chips, Pair<Symbol<Rows>, Pair<ColTile, ColElem>>>,
            (usize, SubRange<COUNT>),
        ),
    ) -> Self::Output {
        type Inner<CT, CE> = Pair<CT, CE>;
        type TileRows<R, C, S, E, CT, CE> = Symbol<CapTileRows<R, C, S, E, Inner<CT, CE>>>;
        type MatchedCol<R, C, S, E, CT, CE, const N: usize> = Symbol<
            SubRangeAxis<C, S, E, m![{ CapTileFactor<R, C, S, E, Inner<CT, CE>> }, { CE }], N>,
        >;
        check_dm_bounds::<Cluster, Slice>();
        const {
            let rows = CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE;
            assert!(
                COUNT > 0 && COUNT <= ColTile::SIZE && rows > 0 && Rows::SIZE.is_multiple_of(rows),
                "2D SubRange HBM->DM read requires valid row tile and COUNT <= ColTile::SIZE"
            );
        }
        let col_start = col_start % const { ColTile::SIZE - COUNT + 1 };
        let r_idx = row_tile
            % const {
                Rows::SIZE
                    / CapTileRows::<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>>::SIZE
            };
        // SAFETY: Rows divides by TileRows; relabels COUNT sub-range axis to match destination DM.
        let view = unsafe {
            src.view()
                .reshape::<Chips, m![
                    Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> }),
                    { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                    { ColTile },
                    { ColElem }
                ]>()
                .tile::<m![Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })], 1, m![
                    Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                        = 1 # (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                    { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                    { ColTile },
                    { ColElem }
                ]>(r_idx)
                .tile::<ColTile, COUNT, m![
                    Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                        = 1 # (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                    { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                    { ColTile } = { COUNT } # ({ Symbol<SizeOf<ColTile>> }),
                    { ColElem }
                ]>(col_start)
                .reshape::<Chips, m![
                    Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })
                        = 1 # (Rows / ({ TileRows<Rows, Cluster, Slice, Elem, ColTile, ColElem> })),
                    { CapTileFactor<Rows, Cluster, Slice, Elem, Inner<ColTile, ColElem>> },
                    { MatchedCol<Rows, Cluster, Slice, Elem, ColTile, ColElem, COUNT> }
                        # ({ Symbol<SizeOf<ColTile>> }),
                    { ColElem }
                ]>()
        };
        let mut out = Self::Output::new();
        view.to_dm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<'a, D, Chips, SrcCluster, Prefix, TileAxis, Suffix, SrcElem, DstElem>
    Module<(
        &'a DmTensor<D, Chips, SrcCluster, Pair<Prefix, Pair<TileAxis, Suffix>>, SrcElem>,
        usize,
    )> for Transfer<HbmTensor<D, Chips, DstElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    Prefix: M + 'static,
    TileAxis: M + 'static,
    Suffix: M + 'static,
    SrcElem: M,
    DstElem: M,
{
    type Output = HbmTensor<D, Chips, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, Pair<Prefix, Pair<TileAxis, Suffix>>, SrcElem>,
            usize,
        ),
    ) -> Self::Output {
        const {
            assert!(
                TileAxis::SIZE > 0,
                "DM->HBM slice_tile axis must have non-zero size"
            );
        }
        let mut out = Self::Output::new();
        src.view()
            .slice_tile::<
                TileAxis,
                1,
                m![{ Prefix }, { TileAxis } = 1 # ({ Symbol<SizeOf<TileAxis>> }), { Suffix }],
            >(index % TileAxis::SIZE)
            .to_hbm_view(&mut device.tdma, out.view_mut());
        out
    }
}

impl<'a, D, Chips, Cluster, Prefix, TileAxis, Suffix, Elem, Cap, SrcInner>
    Module<(
        DmTensor<D, Chips, Cluster, Pair<Prefix, Pair<TileAxis, Suffix>>, Elem>,
        usize,
        &'a HbmTensor<D, Chips, Pair<Symbol<Cap>, SrcInner>>,
        usize,
    )> for Transfer<DmTensor<D, Chips, Cluster, Pair<Prefix, Pair<TileAxis, Suffix>>, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: ConstMapping + 'static,
    Prefix: ConstMapping + 'static,
    TileAxis: ConstMapping + 'static,
    Suffix: ConstMapping + 'static,
    Elem: LeadingAxis + ConstMapping + 'static,
    Cap: AxisName,
    SrcInner: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Pair<Prefix, Pair<TileAxis, Suffix>>, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, dst_index, src, src_index): (
            DmTensor<D, Chips, Cluster, Pair<Prefix, Pair<TileAxis, Suffix>>, Elem>,
            usize,
            &'a HbmTensor<D, Chips, Pair<Symbol<Cap>, SrcInner>>,
            usize,
        ),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Pair<Prefix, Pair<TileAxis, Suffix>>>();
        const {
            assert!(
                TileAxis::SIZE > 0,
                "DM destination slice_tile axis must have non-zero size"
            );
            assert!(
                Cap::SIZE > 0,
                "HBM source tile axis must have non-zero size"
            );
        }
        let slot = dst.view_mut().slice_tile::<
            TileAxis,
            1,
            m![{ Prefix }, { TileAxis } = 1 #{!} ({ Symbol<SizeOf<TileAxis>> }), { Suffix }],
        >(dst_index % TileAxis::SIZE);
        if const {
            SrcInner::MAP.covers_named(
                Cluster::MAP
                    .concat(Pair::<Prefix, Suffix>::MAP)
                    .concat(Elem::MAP),
            )
        } {
            let src_tile = src
                .view()
                .tile::<m![Cap], 1, m![Cap = 1 # ({ Symbol<SizeOf<m![Cap]>> }), { SrcInner }]>(
                    src_index % Cap::SIZE,
                );
            src_tile.to_dm_view(&mut device.tdma, slot);
        } else {
            let src_tile = read_mapped::<
                D,
                Chips,
                Cap,
                Cluster,
                Pair<Prefix, Suffix>,
                Elem,
                SrcInner,
                SrcInner,
            >(src, src_index);
            src_tile.to_dm_view(&mut device.tdma, slot);
        }
        dst
    }
}

trait NonTripleSlice: M {}

impl<A: AxisName> NonTripleSlice for Symbol<A> {}
impl<const N: usize> NonTripleSlice for Broadcast<N> {}
impl<L: M, F: Count> NonTripleSlice for Modulo<L, F> {}
impl<L: M, F: Count> NonTripleSlice for Stride<L, F> {}
impl<L: M, F: Count> NonTripleSlice for Resize<L, F> {}
impl<L: M, F: Count, const K: PaddingKind> NonTripleSlice for Padding<L, F, K> {}

trait NonTripleDmSlice: M {}

impl<T: NonTripleSlice> NonTripleDmSlice for T {}
impl<L: M, R: NonTripleSlice> NonTripleDmSlice for Pair<L, R> {}

trait ElemTileFallback: ConstMapping {
    fn write_elem<D, Chips, Cluster, Slice, SrcElem>(
        _: &mut Device,
        _: &mut DmTensor<D, Chips, Cluster, Slice, Self>,
        _: usize,
        _: &HbmTensor<D, Chips, SrcElem>,
    ) where
        D: MaterializableScalar,
        Chips: M,
        Cluster: ConstMapping,
        Slice: M,
        SrcElem: M,
    {
        panic!("HBM->DM slice_tile source volume does not match destination slice")
    }
}

impl<const SIZE: usize> ElemTileFallback for Broadcast<SIZE> {}
impl<A: AxisName> ElemTileFallback for Symbol<A> {}
impl<L: ConstMapping, F: Count + 'static> ElemTileFallback for Stride<L, F> {}
impl<L: ConstMapping, F: Count + 'static> ElemTileFallback for Modulo<L, F> {}
impl<L: ConstMapping, F: Count + 'static> ElemTileFallback for Resize<L, F> {}
impl<L: ConstMapping, F: Count + 'static, const KIND: PaddingKind> ElemTileFallback
    for Padding<L, F, KIND>
{
}

impl<L: ConstMapping + 'static, R: ConstMapping> ElemTileFallback for Pair<L, R> {
    fn write_elem<D, Chips, Cluster, Slice, SrcElem>(
        device: &mut Device,
        dst: &mut DmTensor<D, Chips, Cluster, Slice, Self>,
        index: usize,
        src: &HbmTensor<D, Chips, SrcElem>,
    ) where
        D: MaterializableScalar,
        Chips: M,
        Cluster: ConstMapping,
        Slice: M,
        SrcElem: M,
    {
        const {
            assert!(L::SIZE > 0, "DM Elem tile axis must have non-zero size");
        }
        let slot = dst
            .view_mut()
            .tile::<L, 1, m![{ L } = 1 #{!} ({ Symbol<SizeOf<L>> }), { R }]>(index % L::SIZE);
        src.view().to_dm_view(&mut device.tdma, slot);
    }
}

trait SliceTileWrite: ConstMapping + 'static {
    fn write_slice<D, Chips, Cluster, Outer, Elem, SrcElem>(
        device: &mut Device,
        dst: &mut DmTensor<D, Chips, Cluster, Pair<Outer, Self>, Elem>,
        index: usize,
        src: &HbmTensor<D, Chips, SrcElem>,
    ) where
        D: MaterializableScalar,
        Chips: M,
        Cluster: ConstMapping,
        Outer: ConstMapping + 'static,
        Elem: ElemTileFallback,
        SrcElem: M,
    {
        if const { Cluster::Live::SIZE * Self::Live::SIZE * Elem::Live::SIZE == SrcElem::SIZE } {
            const {
                assert!(
                    Outer::SIZE > 0,
                    "DM destination slice_tile axis must have non-zero size"
                );
            }
            let slot = dst.view_mut().slice_tile::<
                Outer,
                1,
                m![{ Outer } = 1 #{!} ({ Symbol<SizeOf<Outer>> }), { Self }],
            >(index % Outer::SIZE);
            src.view().to_dm_view(&mut device.tdma, slot);
        } else {
            Elem::write_elem(device, dst, index, src);
        }
    }
}

impl<const SIZE: usize> SliceTileWrite for Broadcast<SIZE> {}
impl<A: AxisName> SliceTileWrite for Symbol<A> {}
impl<L: ConstMapping + 'static, F: Count + 'static> SliceTileWrite for Stride<L, F> {}
impl<L: ConstMapping + 'static, F: Count + 'static> SliceTileWrite for Modulo<L, F> {}
impl<L: ConstMapping + 'static, F: Count + 'static> SliceTileWrite for Resize<L, F> {}
impl<L: ConstMapping + 'static, F: Count + 'static, const KIND: PaddingKind> SliceTileWrite
    for Padding<L, F, KIND>
{
}

impl<Mid: ConstMapping + 'static, Tail: ConstMapping + 'static> SliceTileWrite for Pair<Mid, Tail> {
    fn write_slice<D, Chips, Cluster, Outer, Elem, SrcElem>(
        device: &mut Device,
        dst: &mut DmTensor<D, Chips, Cluster, Pair<Outer, Self>, Elem>,
        index: usize,
        src: &HbmTensor<D, Chips, SrcElem>,
    ) where
        D: MaterializableScalar,
        Chips: M,
        Cluster: ConstMapping,
        Outer: ConstMapping + 'static,
        Elem: ElemTileFallback,
        SrcElem: M,
    {
        if const { Cluster::Live::SIZE * Self::Live::SIZE * Elem::Live::SIZE == SrcElem::SIZE } {
            const {
                assert!(
                    Outer::SIZE > 0,
                    "DM destination slice_tile axis must have non-zero size"
                );
            }
            let slot = dst.view_mut().slice_tile::<
                Outer,
                1,
                m![{ Outer } = 1 #{!} ({ Symbol<SizeOf<Outer>> }), { Self }],
            >(index % Outer::SIZE);
            src.view().to_dm_view(&mut device.tdma, slot);
        } else {
            const {
                assert!(
                    Mid::SIZE > 0,
                    "DM destination slice_tile axis must have non-zero size"
                );
            }
            let slot = dst.view_mut().slice_tile::<
                Mid,
                1,
                m![{ Outer }, { Mid } = 1 #{!} ({ Symbol<SizeOf<Mid>> }), { Tail }],
            >(index % Mid::SIZE);
            src.view().to_dm_view(&mut device.tdma, slot);
        }
    }
}

trait ReadPairTile<
    D: MaterializableScalar,
    X: M,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Tile: AxisName,
>: ConstMapping + 'static
{
    fn read(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem>;

    fn read_matched(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem>
    where
        Elem: LeadingAxis,
    {
        Self::read(device, src, index)
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Tile: AxisName,
> ReadPairTile<D, X, Inner, Cluster, Slice, Elem, Tile> for Symbol<Cap>
{
    fn read(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem> {
        read_tile::<D, X, Cap, Tile, Inner, Inner>(src, index).to_dm(&mut device.tdma)
    }

    fn read_matched(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem>
    where
        Elem: LeadingAxis,
    {
        if const { Elem::HAS_INNER && Inner::SIZE == Elem::InnerAxis::SIZE } {
            read_mapped::<
                D,
                X,
                Cap,
                Cluster,
                Slice,
                Elem,
                Inner,
                Symbol<MatchedInner<Elem, Inner>>,
            >(src, index)
            .to_dm(&mut device.tdma)
        } else {
            read_mapped::<D, X, Cap, Cluster, Slice, Elem, Inner, Inner>(src, index)
                .to_dm(&mut device.tdma)
        }
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Tile: AxisName,
    A: ConstMapping + 'static,
    B: Count + 'static,
> ReadPairTile<D, X, Inner, Cluster, Slice, Elem, Tile> for Stride<A, B>
{
    fn read(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem> {
        read_pair(device, src, index)
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Tile: AxisName,
    A: ConstMapping + 'static,
    B: Count + 'static,
> ReadPairTile<D, X, Inner, Cluster, Slice, Elem, Tile> for Modulo<A, B>
{
    fn read(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem> {
        read_pair(device, src, index)
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Tile: AxisName,
    const N: usize,
> ReadPairTile<D, X, Inner, Cluster, Slice, Elem, Tile> for Broadcast<N>
{
    fn read(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem> {
        read_pair(device, src, index)
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Tile: AxisName,
    A: ConstMapping + 'static,
    B: ConstMapping + 'static,
> ReadPairTile<D, X, Inner, Cluster, Slice, Elem, Tile> for Pair<A, B>
{
    fn read(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem> {
        read_pair(device, src, index)
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Tile: AxisName,
    A: ConstMapping + 'static,
    B: Count + 'static,
    const K: PaddingKind,
> ReadPairTile<D, X, Inner, Cluster, Slice, Elem, Tile> for Padding<A, B, K>
{
    fn read(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem> {
        read_pair(device, src, index)
    }
}

impl<
    D: MaterializableScalar,
    X: M,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Tile: AxisName,
    A: ConstMapping + 'static,
    B: Count + 'static,
> ReadPairTile<D, X, Inner, Cluster, Slice, Elem, Tile> for Resize<A, B>
{
    fn read(
        device: &mut Device,
        src: &HbmTensor<D, X, Pair<Self, Inner>>,
        index: usize,
    ) -> DmTensor<D, X, Cluster, Slice, Elem> {
        read_pair(device, src, index)
    }
}

pub(super) const fn resolve_tile<
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    I: ConstMapping,
>() -> (Ident, usize, usize) {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.disjoint_axis(I::MAP) {
        Some(info) => info,
        None => (Ident::new("Tile"), 1, 1),
    }
}

const fn resolve_cap<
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

fn read_tile<
    'a,
    D: MaterializableScalar,
    X: M,
    Cap: AxisName,
    Tile: AxisName,
    SrcInner: M,
    DstInner: M,
>(
    src: &'a HbmTensor<D, X, Pair<Symbol<Cap>, SrcInner>>,
    index: usize,
) -> HbmTensorView<'a, D, X, ReadTile<Cap, Tile, DstInner>> {
    const {
        assert!(
            Cap::SIZE.is_multiple_of(Tile::SIZE),
            "HBM tile capacity must divide by tile size"
        );
    }
    let tile = index % const { Cap::SIZE / Tile::SIZE };
    // SAFETY: `Cap` divides by `Tile` and caller verified `SrcInner::SIZE == DstInner::SIZE`.
    unsafe {
        src.view()
            .reshape::<X, m![Cap / Tile, Tile, { DstInner }]>()
    }
    .tile::<m![Cap / Tile], 1, ReadTile<Cap, Tile, DstInner>>(tile)
}

fn write_tile<'a, D: MaterializableScalar, X: M, Cap: AxisName, Tile: AxisName, Inner: M>(
    dst: &'a mut HbmTensor<D, X, Pair<Symbol<Cap>, Inner>>,
    index: usize,
) -> HbmTensorViewMut<'a, D, X, WriteTile<Cap, Tile, Inner>> {
    const {
        assert!(
            Cap::SIZE.is_multiple_of(Tile::SIZE),
            "HBM tile capacity must divide by tile size"
        );
    }
    let tile = index % const { Cap::SIZE / Tile::SIZE };
    // SAFETY: `Pair<Symbol<Cap>, Inner>` preserves exact element count and row-major wire order.
    unsafe {
        dst.view_mut()
            .reshape::<X, m![Cap / Tile, Tile, { Inner }]>()
    }
    .tile::<m![Cap / Tile], 1, WriteTile<Cap, Tile, Inner>>(tile)
}

fn read_mapped<
    'a,
    D: MaterializableScalar,
    X: M,
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    SrcInner: ConstMapping + 'static,
    DstInner: M,
>(
    src: &'a HbmTensor<D, X, Pair<Symbol<Cap>, SrcInner>>,
    index: usize,
) -> HbmTensorView<'a, D, X, ReadMappedTile<Cap, C, S, E, SrcInner, DstInner>> {
    const {
        let rows = CapTileRows::<Cap, C, S, E, SrcInner>::SIZE;
        assert!(
            rows > 0 && Cap::SIZE.is_multiple_of(rows),
            "HBM tile capacity must divide by tile row count"
        );
    }
    let tile = index % const { Cap::SIZE / CapTileRows::<Cap, C, S, E, SrcInner>::SIZE };
    // SAFETY: Cap divides by TileRows and SrcInner::SIZE == DstInner::SIZE.
    unsafe {
        src.view().reshape::<X, m![
            Cap / ({ Symbol<CapTileRows<Cap, C, S, E, SrcInner>> }),
            { CapTileFactor<Cap, C, S, E, SrcInner> },
            { DstInner }
        ]>()
    }
    .tile::<
        m![Cap / ({ Symbol<CapTileRows<Cap, C, S, E, SrcInner>> })],
        1,
        ReadMappedTile<Cap, C, S, E, SrcInner, DstInner>,
    >(tile)
}

fn write_mapped<
    'a,
    D: MaterializableScalar,
    X: M,
    Cap: AxisName,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: LeadingAxis + ConstMapping + 'static,
    Inner: ConstMapping + 'static,
>(
    dst: &'a mut HbmTensor<D, X, Pair<Symbol<Cap>, Inner>>,
    index: usize,
) -> HbmTensorViewMut<'a, D, X, WriteMappedTile<Cap, C, S, E, Inner>> {
    const {
        let rows = CapTileRows::<Cap, C, S, E, Inner>::SIZE;
        assert!(
            rows > 0 && Cap::SIZE.is_multiple_of(rows),
            "HBM tile capacity must divide by tile row count"
        );
    }
    let tile = index % const { Cap::SIZE / CapTileRows::<Cap, C, S, E, Inner>::SIZE };
    // SAFETY: Cap divides by TileRows, preserving exact element count and row-major order.
    unsafe {
        dst.view_mut().reshape::<X, m![
            Cap / ({ Symbol<CapTileRows<Cap, C, S, E, Inner>> }),
            { CapTileFactor<Cap, C, S, E, Inner> },
            { Inner }
        ]>()
    }
    .tile::<
        m![Cap / ({ Symbol<CapTileRows<Cap, C, S, E, Inner>> })],
        1,
        WriteMappedTile<Cap, C, S, E, Inner>,
    >(tile)
}

fn read_chunk<
    D: MaterializableScalar,
    X: M,
    Src: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    Chunk: M,
    const BCAST_CLUSTER: bool,
>(
    device: &mut Device,
    src: &HbmTensor<D, X, Src>,
    index: usize,
) -> DmTensor<D, X, Cluster, Slice, Elem> {
    if const { Chunk::SIZE > 0 && Src::SIZE.is_multiple_of(Chunk::SIZE) } {
        type Chunks<Src, C, S, E, const B: bool> = Symbol<ExactChunks<Src, C, S, E, B>>;
        let tile = index % ExactChunks::<Src, Cluster, Slice, Elem, BCAST_CLUSTER>::SIZE;
        // SAFETY: `ExactChunks * Chunk == Src::SIZE`, preserving element count and row-major order.
        unsafe {
            src.view().reshape::<X, Padding<
                m![{ Chunks<Src, Cluster, Slice, Elem, BCAST_CLUSTER> }, { Chunk }],
                Symbol<SizeOf<Src>>,
                { PaddingKind::Top },
            >>()
        }
        .tile::<
            Chunks<Src, Cluster, Slice, Elem, BCAST_CLUSTER>,
            1,
            m![1 # ({ Chunks<Src, Cluster, Slice, Elem, BCAST_CLUSTER> }), { Chunk }],
        >(tile)
        .to_dm(&mut device.tdma)
    } else {
        // SAFETY: `Chunk::SIZE <= Src::SIZE` and `Src::SIZE / Chunk::SIZE == 1`, reading prefix `0..Chunk::SIZE`.
        unsafe {
            src.view()
                .reshape::<X, Padding<Chunk, Symbol<SizeOf<Src>>, { PaddingKind::Top }>>()
        }
        .to_dm(&mut device.tdma)
    }
}

#[inline(always)]
fn each_chip<Chips: M, T>(dst: &mut T, mut f: impl FnMut(usize, &mut T)) {
    if const { Chips::SIZE == 2 } {
        f(0, dst);
        f(1, dst);
    } else if const { Chips::SIZE == 4 } {
        f(0, dst);
        f(1, dst);
        f(2, dst);
        f(3, dst);
    } else {
        for chip in 0..Chips::SIZE {
            f(chip, dst);
        }
    }
}

const fn is_cluster_outer(src: ConstMap, cluster: ConstMap) -> bool {
    let cs = cluster.size();
    let ss = src.size();
    if cs <= 1 || !ss.is_multiple_of(cs) {
        return false;
    }
    match src.try_split_tail(ss / cs) {
        Some((head, _)) => head.eq(cluster),
        None => false,
    }
}

fn read_cluster_chunk<
    D: MaterializableScalar,
    X: M,
    Src: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
>(
    device: &mut Device,
    src: &HbmTensor<D, X, Src>,
    index: usize,
) -> DmTensor<D, X, Cluster, Slice, Elem> {
    type Chunks<Src, C, S, E> = Symbol<ExactChunks<Src, C, S, E, false>>;
    type InnerChunk<S, E> = Pair<S, E>;
    let tile = index % ExactChunks::<Src, Cluster, Slice, Elem, false>::SIZE;
    // SAFETY: `Cluster::Live * ExactChunks * Slice::Live * Elem::Live == Src::SIZE`.
    unsafe {
        src.view().reshape::<X, Padding<
            m![
                { Cluster::Live },
                { Chunks<Src, Cluster, Slice, Elem> },
                { InnerChunk<Slice::Live, Elem::Live> }
            ],
            Symbol<SizeOf<Src>>,
            { PaddingKind::Top },
        >>()
    }
    .tile::<Chunks<Src, Cluster, Slice, Elem>, 1, m![
        { Cluster::Live },
        1 # ({ Chunks<Src, Cluster, Slice, Elem> }),
        { InnerChunk<Slice::Live, Elem::Live> }
    ]>(tile)
    .to_dm(&mut device.tdma)
}

fn read_pair<
    D: MaterializableScalar,
    X: M,
    Outer: ConstMapping + 'static,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
>(
    device: &mut Device,
    src: &HbmTensor<D, X, Pair<Outer, Inner>>,
    index: usize,
) -> DmTensor<D, X, Cluster, Slice, Elem> {
    const {
        let src_map = Pair::<Outer, Inner>::MAP;
        let dst_all = Cluster::MAP.concat(Slice::MAP).concat(Elem::MAP);
        let bcast_cluster = !Cluster::MAP.shares_axis(src_map)
            && !Cluster::MAP.shares_axis(Slice::MAP)
            && !Cluster::MAP.shares_axis(Elem::MAP);
        let chunk_map = if bcast_cluster {
            Slice::MAP.concat(Elem::MAP)
        } else {
            dst_all
        };
        let covers = Inner::MAP.covers_named(chunk_map);
        let chunk = if bcast_cluster {
            Slice::Live::SIZE * Elem::Live::SIZE
        } else {
            Cluster::Live::SIZE * Slice::Live::SIZE * Elem::Live::SIZE
        };
        assert!(
            covers
                || (chunk > 0
                    && chunk <= Pair::<Outer, Inner>::SIZE
                    && (Pair::<Outer, Inner>::SIZE.is_multiple_of(chunk)
                        || Pair::<Outer, Inner>::SIZE / chunk == 1)),
            "tiled HBM read chunk must match Inner, evenly divide source HBM volume, or cover a single prefix"
        );
        assert!(
            covers || src_map.preserves_order(chunk_map),
            "tiled HBM read (Cluster, Slice, Elem) non-broadcast axes must preserve HBM row-major order"
        );
    }
    if const {
        let src_map = Pair::<Outer, Inner>::MAP;
        let bcast_cluster = !Cluster::MAP.shares_axis(src_map)
            && !Cluster::MAP.shares_axis(Slice::MAP)
            && !Cluster::MAP.shares_axis(Elem::MAP);
        let chunk_map = if bcast_cluster {
            Slice::MAP.concat(Elem::MAP)
        } else {
            Cluster::MAP.concat(Slice::MAP).concat(Elem::MAP)
        };
        Inner::MAP.covers_named(chunk_map)
    } {
        let tile = index % Outer::SIZE;
        src.view()
            .tile::<Outer, 1, m![1 # ({ Symbol<SizeOf<Outer>> }), { Inner }]>(tile)
            .to_dm(&mut device.tdma)
    } else if const {
        !Cluster::MAP.shares_axis(Pair::<Outer, Inner>::MAP)
            && !Cluster::MAP.shares_axis(Slice::MAP)
            && !Cluster::MAP.shares_axis(Elem::MAP)
    } {
        read_chunk::<
            D,
            X,
            Pair<Outer, Inner>,
            Cluster,
            Slice,
            Elem,
            Pair<Slice::Live, Elem::Live>,
            true,
        >(device, src, index)
    } else if const {
        ExactChunks::<Pair<Outer, Inner>, Cluster, Slice, Elem, false>::SIZE > 1
            && is_cluster_outer(Pair::<Outer, Inner>::MAP, Cluster::MAP)
    } {
        read_cluster_chunk::<D, X, Pair<Outer, Inner>, Cluster, Slice, Elem>(device, src, index)
    } else {
        read_chunk::<
            D,
            X,
            Pair<Outer, Inner>,
            Cluster,
            Slice,
            Elem,
            Pair<Cluster::Live, Pair<Slice::Live, Elem::Live>>,
            false,
        >(device, src, index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::method::{Direct, Main};
    use crate::tensor::scaled::Fp8Block;

    axes![
        Wide = 12288,
        SpillGroups = 8,
        SpillCap = 1024,
        Spill256 = 256,
        Spill64 = 64,
        Chips = 4,
        Cols = 8,
        Rows = 32,
        Tile = 8,
        Width = 64,
        Out = 4,
        Slots = 16
    ];

    fn verify_scaled_spill(
        device: &mut Device,
        src_256: &Scaled<
            DmTensor<
                f8e4m3,
                m![1],
                m![2],
                m![SpillGroups, Wide % 768 / 384, 1 # 2, 1 # 8],
                m![Spill256 % 8, Spill256 / 8, Wide % 384],
            >,
            DmTensor<
                f32,
                m![1],
                m![2],
                m![SpillGroups, Wide % 768 / 384, 1 # 2, 1 # 8],
                m![Wide % 384 / 128, Spill256],
            >,
            Fp8Block,
        >,
    ) {
        type SpillHbm = Scaled<
            HbmTensor<f8e4m3, m![1], m![SpillCap, 2, SpillGroups, Wide % 768 / 384, Wide % 384]>,
            HbmTensor<f32, m![1], m![SpillCap, 2, SpillGroups, Wide % 768 / 384, Wide % 384 / 128]>,
            Fp8Block,
        >;
        type Bcast64 = Scaled<
            DmTensor<
                f8e4m3,
                m![1],
                m![2],
                m![16, SpillGroups, Wide % 768 / 384],
                m![Spill64 % 8, Spill64 / 8, Wide % 384],
            >,
            DmTensor<
                f32,
                m![1],
                m![2],
                m![16, SpillGroups, Wide % 768 / 384],
                m![Wide % 384 / 128, Spill64],
            >,
            Fp8Block,
        >;
        let buf = SpillHbm::new(HbmTensor::new(), HbmTensor::new());
        let written = Transfer::<SpillHbm, Tdma>::new().forward(device, (buf, 0, src_256));
        let _: Bcast64 = Transfer::<Bcast64, Tdma>::new().forward(device, (&written, 0));
    }

    fn verify_tiled_primitives(
        device: &mut Device,
        hbm_2d: HbmTensor<bf16, m![Chips], m![Rows, Cols, Width]>,
        hbm_local: HbmTensor<bf16, m![Chips], m![Out, Cols, Width]>,
        dm_sub: &DmTensor<bf16, m![Chips], m![1], m![Tile], m![Cols % 2, Width]>,
        dm_local: &DmTensor<bf16, m![Chips], m![1], m![1], m![Out, Width]>,
        hbm_shard: &HbmTensor<bf16, m![Chips], m![Out, Chips, Width]>,
        dm_slice_dst: DmTensor<bf16, m![1], m![1], m![Out, Tile], m![Width]>,
        hbm_slice_src: &HbmTensor<bf16, m![1], m![Tile, Width]>,
        dm_spm_src: &DmTensor<bf16, m![1], m![1], m![1], m![Slots, Width]>,
        fp8_half_dm: &DmTensor<f8e4m3, m![1], m![1], m![1], m![Out, 16]>,
    ) {
        type Hbm2d = HbmTensor<bf16, m![Chips], m![Rows, Cols, Width]>;
        type HbmLocal = HbmTensor<bf16, m![Chips], m![Out, Cols, Width]>;
        type ShardDm = DmTensor<bf16, m![Chips], m![1], m![1], m![Width]>;
        type SliceDst = DmTensor<bf16, m![1], m![1], m![Out, Tile], m![Width]>;
        type SpmDst = SpmTensor<bf16, m![1], m![1], m![1], m![Width]>;
        type Fp8Trf = TrfTensor<f8e4m3, m![1], m![1], m![1], m![Out], m![32]>;

        let _ = Transfer::<Hbm2d, Tdma>::new()
            .forward(device, (hbm_2d, (LocalFirst(0), SubRange::<2>(0)), dm_sub));
        let _ = Transfer::<HbmLocal, Tdma>::new()
            .forward(device, (hbm_local, ((), LocalFirst(0)), dm_local));
        let _: ShardDm =
            Transfer::<ShardDm, Tdma>::new().forward(device, (hbm_shard, ChipShard(0)));
        let _: SliceDst =
            Transfer::<SliceDst, Tdma>::new().forward(device, (dm_slice_dst, 0, hbm_slice_src));
        let _: SpmDst = Transfer::<SpmDst, Tdma>::new().forward(device, (dm_spm_src, 0));
        let _: Fp8Trf = Transfer::<Fp8Trf, Direct<Main>>::new().forward(device, fp8_half_dm);
    }

    /// Runtime-axis Scaled HBM spill supports empty declaration, 256-row write, and 64-row broadcast read.
    #[test]
    fn instantiates_scaled_spill() {
        let _ = verify_scaled_spill;
    }

    /// Tiled LocalFirst/SubRange, ChipShard DM load, untiled HBM->DM slice_tile, tiled DM->SPM, and
    /// FP8 half-flit direct TRF transfers instantiate cleanly.
    #[test]
    fn instantiates_tiled_primitives() {
        let _ = verify_tiled_primitives;
    }
}
