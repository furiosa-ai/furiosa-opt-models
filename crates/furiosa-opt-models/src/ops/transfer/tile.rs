//! Tiled HBM <-> DM and in-slice chunked DM transfers unified directly on [`Transfer`].

use core::any::type_name;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::map::{AxisFactor, ConstMap, ConstMapping, SizeOf};
use super::{Transfer, check_dm_bounds, check_vrf};
use crate::Op;
use crate::ops::method::{Direct, Sub, Tdma};
use crate::ops::scaled::{ScaleFormat, Scaled};
use crate::specialize::TRF;
use crate::tensor::mapping::Packet;

type ReadTile<Cap, Tile, Inner> = m![Cap / Tile = 1 # (Cap / Tile), Tile, { Inner }];
type WriteTile<Cap, Tile, Inner> = m![Cap / Tile = 1 #{!} (Cap / Tile), Tile, { Inner }];

/// Extracts the leading named axis and optional trailing axis from a DM element mapping.
pub trait LeadingAxis: M {
    type Axis: AxisName;
    type Factor: M;
    type InnerAxis: AxisName;
    const HAS_INNER: bool;
}

#[derive(Clone, Debug)]
pub struct NoInnerAxis;

impl AxisName for NoInnerAxis {
    const NAME: Ident = Ident::new("NoInnerAxis");
    const SIZE: usize = 0;
}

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

pub(super) const fn resolve_tile_axis<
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

const fn resolve_cap_tile_axis<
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

pub(super) struct DisjointTileAxis<C, S, E, I>(PhantomData<fn() -> (C, S, E, I)>);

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
    const NAME: Ident = resolve_tile_axis::<C, S, E, I>().0;
    const SIZE: usize = resolve_tile_axis::<C, S, E, I>().1;
}

pub(super) struct DisjointTileRows<C, S, E, I>(PhantomData<fn() -> (C, S, E, I)>);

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
    const SIZE: usize = resolve_tile_axis::<C, S, E, I>().2;
}

struct CapTileAxis<Cap, C, S, E, I>(PhantomData<fn() -> (Cap, C, S, E, I)>);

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
    const NAME: Ident = resolve_cap_tile_axis::<Cap, C, S, E, I>().0;
    const SIZE: usize = resolve_cap_tile_axis::<Cap, C, S, E, I>().1;
}

struct CapTileRows<Cap, C, S, E, I>(PhantomData<fn() -> (Cap, C, S, E, I)>);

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
    const SIZE: usize = resolve_cap_tile_axis::<Cap, C, S, E, I>().2;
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

fn read_tile_mapped<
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

fn write_tile_mapped<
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

impl<'a, D, Chips, Outer, Inner, Cluster, Slice, Elem>
    Op<(&'a HbmTensor<D, Chips, Pair<Outer, Inner>>, usize)>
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
    Op<(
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
        let view = write_tile_mapped::<D, Chips, Cap, Cluster, Slice, Elem, Inner>(&mut dst, index);
        src.view().to_hbm_view(&mut device.tdma, view);
        dst
    }
}

impl<'a, D, Chips, A, B, Inner, Cluster, Slice, Elem>
    Op<(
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

impl<'a, D, X, E, C, S, SrcE> Op<(HbmTensor<D, X, E>, &'a DmTensor<D, X, C, S, SrcE>, usize)>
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

impl<'a, D, X, C, S, E, HbmE> Op<(DmTensor<D, X, C, S, E>, &'a HbmTensor<D, X, HbmE>, usize)>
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

struct ExactChunks<Src, C, S, E, const BCAST_CLUSTER: bool>(PhantomData<fn() -> (Src, C, S, E)>);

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

fn read_chunk_view<
    'a,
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
    src: &'a HbmTensor<D, X, Src>,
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

fn read_pair_chunk<
    'a,
    D: MaterializableScalar,
    X: M,
    Outer: ConstMapping + 'static,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
>(
    device: &mut Device,
    src: &'a HbmTensor<D, X, Pair<Outer, Inner>>,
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
            covers || src_map.preserves_row_major_order(chunk_map),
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
        read_chunk_view::<
            D,
            X,
            Pair<Outer, Inner>,
            Cluster,
            Slice,
            Elem,
            Pair<Slice::Live, Elem::Live>,
            true,
        >(device, src, index)
    } else {
        read_chunk_view::<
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
            read_tile_mapped::<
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
            read_tile_mapped::<D, X, Cap, Cluster, Slice, Elem, Inner, Inner>(src, index)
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
        read_pair_chunk(device, src, index)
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
        read_pair_chunk(device, src, index)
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
        read_pair_chunk(device, src, index)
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
        read_pair_chunk(device, src, index)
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
        read_pair_chunk(device, src, index)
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
        read_pair_chunk(device, src, index)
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
    Op<(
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
    Op<(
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

#[derive(Clone, Debug)]
struct FlitDiv<D, E>(PhantomData<(D, E)>);

impl<D: Scalar, E: M + 'static> AxisName for FlitDiv<D, E> {
    const NAME: Ident = Ident::new("FlitDiv");
    const SIZE: usize = if E::SIZE.is_multiple_of(Packet::<D>::SIZE) {
        Packet::<D>::SIZE
    } else {
        1
    };
}

#[derive(Clone, Debug)]
struct PackDiv<D, O, I>(PhantomData<(D, O, I)>);

impl<D: Scalar, O: M + 'static, I: M + 'static> AxisName for PackDiv<D, O, I> {
    const NAME: Ident = Ident::new("PackDiv");
    const SIZE: usize = {
        let inner_bits = I::SIZE * D::BITS;
        if I::SIZE == 1 && inner_bits < 64 && 64_usize.is_multiple_of(inner_bits) {
            let pack = 64 / inner_bits;
            if O::SIZE.is_multiple_of(pack * pack) {
                pack
            } else {
                1
            }
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct PackWidth<D>(PhantomData<D>);

impl<D: Scalar> AxisName for PackWidth<D> {
    const NAME: Ident = Ident::new("PackWidth");
    const SIZE: usize = if D::BITS < 64 && 64_usize.is_multiple_of(D::BITS) {
        64 / D::BITS
    } else {
        Packet::<D>::SIZE
    };
}

type DmChunks<Src, Dst> = m![{ Symbol<SizeOf<Src>> } / ({ Symbol<SizeOf<Dst>> })];
type DmChunkView<Src, Outer, Inner> = m![
    { Outer },
    { DmChunks<Src, Pair<Outer, Inner>> } = 1 # ({ DmChunks<Src, Pair<Outer, Inner>> }),
    { Inner }
];

fn dm_chunk<
    'a,
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
>(
    src: &'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    index: usize,
) -> DmTensorView<'a, D, Chips, DstCluster, DstSlice, DmChunkView<SrcElem, Outer, Inner>> {
    const {
        assert!(
            SrcCluster::SIZE == DstCluster::SIZE && SrcSlice::SIZE == DstSlice::SIZE,
            "DM chunk transfer must preserve cluster and slice counts"
        );
        assert!(
            Pair::<Outer, Inner>::SIZE > 0
                && SrcElem::SIZE.is_multiple_of(Pair::<Outer, Inner>::SIZE),
            "DM source element count must divide evenly by chunk size"
        );
        assert!(
            SrcElem::SIZE / Pair::<Outer, Inner>::SIZE >= 1,
            "DM chunk count must be at least one"
        );
    }
    let chunk = index % const { SrcElem::SIZE / Pair::<Outer, Inner>::SIZE };
    // SAFETY: cluster/slice counts match and `SrcElem` divides evenly into `[Outer, Chunks, Inner]`.
    unsafe {
        src.view().reshape::<Chips, DstCluster, DstSlice, m![
            { Outer },
            { DmChunks<SrcElem, Pair<Outer, Inner>> },
            { Inner }
        ]>()
    }
    .tile::<DmChunks<SrcElem, Pair<Outer, Inner>>, 1, DmChunkView<SrcElem, Outer, Inner>>(chunk)
}

fn copy_chunk<
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
>(
    device: &mut Device,
    src: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    index: usize,
) -> DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>> {
    check_dm_bounds::<DstCluster, DstSlice>();
    const {
        let inner_bits = Inner::SIZE * D::BITS;
        let flit_aligned = Inner::SIZE.is_multiple_of(Packet::<D>::SIZE);
        let sub_flit_commit =
            inner_bits.is_multiple_of(64) && inner_bits >= 64 && inner_bits <= 192;
        let packable_scalar = Inner::SIZE == 1
            && D::BITS < 64
            && 64_usize.is_multiple_of(D::BITS)
            && Outer::SIZE.is_multiple_of(64 / D::BITS);
        assert!(
            flit_aligned || sub_flit_commit || packable_scalar,
            "DM chunk inner extent must be flit-aligned, 8/16/24 B, or a packable scalar"
        );
    }
    let view =
        dm_chunk::<D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, Outer, Inner>(
            src, index,
        );
    if const { Inner::SIZE.is_multiple_of(Packet::<D>::SIZE) } {
        type Time<D, O, I> = m![{ O }, { I } / ({ Symbol<FlitDiv<D, I>> })];
        type Pkt<D, I> = m![{ I } % ({ Symbol<FlitDiv<D, I>> }) # ({ Symbol<Packet<D>> })];
        device
            .sub
            .begin(view)
            .fetch::<Time<D, Outer, Inner>, m![{ Inner } % ({ Symbol<FlitDiv<D, Inner>> })]>()
            .collect::<Time<D, Outer, Inner>, Pkt<D, Inner>>()
            .commit_trim::<Pkt<D, Inner>>()
            .commit()
    } else {
        type Pack<D, O, I> = Symbol<PackDiv<D, O, I>>;
        type Ch<Src, O, I> = DmChunks<Src, Pair<O, I>>;
        type Quad<D, O, I> = m![{ I }, { O } / ({ Pack<D, O, I> }) / ({ Pack<D, O, I> })];
        type B1<D, O, I> = m![{ O } / ({ Pack<D, O, I> }) % ({ Pack<D, O, I> })];
        type B0<D, O, I> = m![{ O } % ({ Pack<D, O, I> })];
        type TransElem<Src, D, O, I> =
            m![{ Quad<D, O, I> }, { B0<D, O, I> }, { Ch<Src, O, I> }, { B1<D, O, I> }];
        type PackedPkt<D, O, I> = m![{ B1<D, O, I> } # ({ Symbol<PackWidth<D>> })];
        type FinalPkt<D, O, I> = m![{ B0<D, O, I> } # ({ Symbol<PackWidth<D>> })];
        type TileElem<Src, D, O, I> = m![
            { Quad<D, O, I> },
            { B0<D, O, I> },
            { Ch<Src, O, I> } = 1 # ({ Ch<Src, O, I> }),
            { B1<D, O, I> }
        ];
        // SAFETY: `SrcElem == Inner * (Outer / Pack^2) * Pack * Pack * Chunks == Outer * Chunks * Inner`.
        let grouped = unsafe {
            src.view().reshape::<Chips, DstCluster, DstSlice, m![
                { Quad<D, Outer, Inner> },
                { B1<D, Outer, Inner> },
                { B0<D, Outer, Inner> },
                { Ch<SrcElem, Outer, Inner> }
            ]>()
        };
        let transposed: DmTensor<
            D,
            Chips,
            DstCluster,
            DstSlice,
            TransElem<SrcElem, D, Outer, Inner>,
        > = device
            .sub
            .begin(grouped)
            .fetch::<
                m![{ Quad<D, Outer, Inner> }, { B1<D, Outer, Inner> }],
                m![{ B0<D, Outer, Inner> }, { Ch<SrcElem, Outer, Inner> }],
            >()
            .collect::<
                m![{ Quad<D, Outer, Inner> }, { B1<D, Outer, Inner> }],
                m![({ B0<D, Outer, Inner> }, { Ch<SrcElem, Outer, Inner> }) # ({ Symbol<Packet<D>> })],
            >()
            .transpose::<
                m![{ Quad<D, Outer, Inner> }, { B0<D, Outer, Inner> }, { Ch<SrcElem, Outer, Inner> }],
                m![{ B1<D, Outer, Inner> } # ({ Symbol<Packet<D>> })],
            >()
            .commit_trim::<PackedPkt<D, Outer, Inner>>()
            .commit();
        let chunk = index % const { SrcElem::SIZE / Pair::<Outer, Inner>::SIZE };
        let tiled = transposed
            .view()
            .tile::<Ch<SrcElem, Outer, Inner>, 1, TileElem<SrcElem, D, Outer, Inner>>(chunk);
        device
            .sub
            .begin(tiled)
            .fetch::<
                m![{ Quad<D, Outer, Inner> }, { B0<D, Outer, Inner> }],
                B1<D, Outer, Inner>,
            >()
            .collect::<
                m![{ Quad<D, Outer, Inner> }, { B0<D, Outer, Inner> }],
                m![{ B1<D, Outer, Inner> } # ({ Symbol<Packet<D>> })],
            >()
            .transpose::<
                m![{ Quad<D, Outer, Inner> }, { B1<D, Outer, Inner> }],
                m![{ B0<D, Outer, Inner> } # ({ Symbol<Packet<D>> })],
            >()
            .commit_trim::<FinalPkt<D, Outer, Inner>>()
            .commit()
    }
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, Outer, Inner>
    Op<(&'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, usize)>
    for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcElem: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
{
    type Output = DmTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (&'a DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>, usize),
    ) -> Self::Output {
        copy_chunk(device, src, index)
    }
}

/// Splits a right-associated TRF element mapping into leading output axes and trailing reduction axis.
pub trait TrfElemSplit: ConstMapping + 'static {
    type Outer: ConstMapping + 'static;
    type Inner: ConstMapping + 'static;
}

impl<L: ConstMapping + 'static, R: AxisFactor + 'static> TrfElemSplit for Pair<L, R> {
    type Outer = L;
    type Inner = R;
}

impl<L: ConstMapping + 'static, R1: ConstMapping + 'static, R2: ConstMapping + 'static> TrfElemSplit
    for Pair<L, Pair<R1, R2>>
where
    Pair<R1, R2>: TrfElemSplit,
{
    type Outer = Pair<L, <Pair<R1, R2> as TrfElemSplit>::Outer>;
    type Inner = <Pair<R1, R2> as TrfElemSplit>::Inner;
}

/// Verifies chunked DM -> TRF reshape geometry and row-major axis/stride compatibility.
pub const fn trf_chunk_valid(
    src_out: ConstMap,
    src_in: ConstMap,
    lane: ConstMap,
    trf_out: ConstMap,
    k: ConstMap,
) -> bool {
    let out_lane = trf_out.concat(lane);
    let out_lane_size = out_lane.size();
    let k_size = k.size();
    if out_lane_size == 0 || k_size == 0 {
        return false;
    }
    let outer_chunked = src_in.size() == k_size && src_out.size().is_multiple_of(out_lane_size);
    let inner_chunked = src_out.size() == out_lane_size && src_in.size().is_multiple_of(k_size);
    if !outer_chunked && !inner_chunked {
        return false;
    }
    if !trf_out.disjoint(lane) || !trf_out.disjoint(k) || !lane.disjoint(k) {
        return false;
    }
    if !src_out.descending_strides() || !out_lane.descending_strides() {
        return false;
    }
    if !src_out.preserves_row_major_order(out_lane) || !out_lane.preserves_row_major_order(src_out)
    {
        return false;
    }
    if !src_in.descending_strides() || !k.descending_strides() {
        return false;
    }
    src_in.preserves_row_major_order(k) && k.preserves_row_major_order(src_in)
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcOut, SrcIn, DstCluster, DstSlice, Lane, TrfOut, K>
    Op<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
        usize,
    )> for Transfer<TrfTensor<D, Chips, DstCluster, DstSlice, Lane, Pair<TrfOut, K>>, Direct<Sub>>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcOut: ConstMapping + 'static,
    SrcIn: ConstMapping + 'static,
    DstCluster: M,
    DstSlice: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: ConstMapping + 'static,
    Pair<TrfOut, K>: TrfElemSplit,
{
    type Output = TrfTensor<D, Chips, DstCluster, DstSlice, Lane, Pair<TrfOut, K>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
            usize,
        ),
    ) -> Self::Output {
        type TrfElem<T, K> = Pair<T, K>;
        type SplitOut<T, K> = <Pair<T, K> as TrfElemSplit>::Outer;
        type SplitK<T, K> = <Pair<T, K> as TrfElemSplit>::Inner;
        type Ch<S, L, E> = DmChunks<S, Pair<L, E>>;
        type Time<D, L, E> = m![{ L }, { E } / ({ Symbol<Packet<D>> })];
        type Pkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
        const {
            let bytes = Lane::SIZE * TrfOut::SIZE * K::SIZE * D::BITS / 8;
            assert!(bytes <= TRF, "Direct TRF transfer exceeds 64 KiB per slice");
            assert!(
                (TrfOut::SIZE * K::SIZE).is_multiple_of(Packet::<D>::SIZE),
                "Direct TRF transfer must be flit-aligned"
            );
            assert!(
                SrcCluster::SIZE == DstCluster::SIZE && SrcSlice::SIZE == DstSlice::SIZE,
                "DM chunk transfer must preserve cluster and slice counts"
            );
            assert!(
                trf_chunk_valid(
                    SrcOut::MAP,
                    SrcIn::MAP,
                    Lane::MAP,
                    SplitOut::<TrfOut, K>::MAP,
                    SplitK::<TrfOut, K>::MAP,
                ),
                "chunked Dm -> Trf layout disagrees with source row-major axis/stride order"
            );
        }
        let chunk =
            index % const { (SrcOut::SIZE * SrcIn::SIZE) / (Lane::SIZE * TrfOut::SIZE * K::SIZE) };
        if const { SrcIn::SIZE == SplitK::<TrfOut, K>::SIZE } {
            type ViewElem<S, L, T, K> = m![
                { Ch<S, L, TrfElem<T, K>> } = 1 # ({ Ch<S, L, TrfElem<T, K>> }),
                { SplitOut<T, K> },
                { L },
                { SplitK<T, K> }
            ];
            // SAFETY: `trf_chunk_valid` proved `SrcOut == Chunks * SplitOut * Lane` and `SrcIn == SplitK`.
            let view = unsafe {
                src.view().reshape::<Chips, DstCluster, DstSlice, m![
                    { Ch<Pair<SrcOut, SrcIn>, Lane, TrfElem<TrfOut, K>> },
                    { SplitOut<TrfOut, K> },
                    { Lane },
                    { SplitK<TrfOut, K> }
                ]>()
            }
            .tile::<Ch<Pair<SrcOut, SrcIn>, Lane, TrfElem<TrfOut, K>>, 1, ViewElem<Pair<SrcOut, SrcIn>, Lane, TrfOut, K>>(chunk);
            device
                .sub
                .begin(view)
                .fetch::<Time<D, Lane, TrfElem<TrfOut, K>>, Pkt<D, TrfElem<TrfOut, K>>>()
                .collect::<Time<D, Lane, TrfElem<TrfOut, K>>, Pkt<D, TrfElem<TrfOut, K>>>()
                .to_trf()
        } else {
            type ViewElem<S, L, T, K> = m![
                { SplitOut<T, K> },
                { L },
                { Ch<S, L, TrfElem<T, K>> } = 1 # ({ Ch<S, L, TrfElem<T, K>> }),
                { SplitK<T, K> }
            ];
            // SAFETY: `trf_chunk_valid` proved `SrcOut == SplitOut * Lane` and `SrcIn == Chunks * SplitK`.
            let view = unsafe {
                src.view().reshape::<Chips, DstCluster, DstSlice, m![
                    { SplitOut<TrfOut, K> },
                    { Lane },
                    { Ch<Pair<SrcOut, SrcIn>, Lane, TrfElem<TrfOut, K>> },
                    { SplitK<TrfOut, K> }
                ]>()
            }
            .tile::<Ch<Pair<SrcOut, SrcIn>, Lane, TrfElem<TrfOut, K>>, 1, ViewElem<Pair<SrcOut, SrcIn>, Lane, TrfOut, K>>(chunk);
            device
                .sub
                .begin(view)
                .fetch::<Time<D, Lane, TrfElem<TrfOut, K>>, Pkt<D, TrfElem<TrfOut, K>>>()
                .collect::<Time<D, Lane, TrfElem<TrfOut, K>>, Pkt<D, TrfElem<TrfOut, K>>>()
                .to_trf()
        }
    }
}

impl<'a, D, Chips, SrcCluster, SrcSlice, SrcOut, SrcIn, DstCluster, DstSlice, Outer, Inner>
    Op<(
        &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
        usize,
    )> for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcOut: M + 'static,
    SrcIn: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>,
            usize,
        ),
    ) -> Self::Output {
        check_vrf::<D, Pair<Outer, Inner>>();
        if const { SrcIn::SIZE == Inner::SIZE } {
            type Ch<S, D> = DmChunks<S, D>;
            type ViewElem<S, O, I> = m![
                { Ch<S, Pair<O, I>> } = 1 # ({ Ch<S, Pair<O, I>> }),
                { O },
                { I }
            ];
            let chunk =
                index % const { (SrcOut::SIZE * SrcIn::SIZE) / (Outer::SIZE * Inner::SIZE) };
            // SAFETY: `SrcOut == Chunks * Outer` and `SrcIn == Inner`.
            let view = unsafe {
                src.view().reshape::<Chips, DstCluster, DstSlice, m![
                    { Ch<Pair<SrcOut, SrcIn>, Pair<Outer, Inner>> },
                    { Outer },
                    { Inner }
                ]>()
            }
            .tile::<Ch<Pair<SrcOut, SrcIn>, Pair<Outer, Inner>>, 1, ViewElem<Pair<SrcOut, SrcIn>, Outer, Inner>>(chunk);
            type Time<D, E> = m![{ E } / ({ Symbol<Packet<D>> })];
            type Pkt<D, E> = m![{ E } % ({ Symbol<Packet<D>> })];
            device
                .sub
                .begin(view)
                .fetch::<Time<D, Pair<Outer, Inner>>, Pkt<D, Pair<Outer, Inner>>>()
                .collect::<Time<D, Pair<Outer, Inner>>, Pkt<D, Pair<Outer, Inner>>>()
                .to_vrf()
        } else {
            let staged = copy_chunk::<
                D,
                Chips,
                SrcCluster,
                SrcSlice,
                Pair<SrcOut, SrcIn>,
                DstCluster,
                DstSlice,
                Outer,
                Inner,
            >(device, src, index);
            Op::forward(
                &Transfer::<
                    VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>,
                    Direct<Sub>,
                >::new(),
                device,
                &staged,
            )
        }
    }
}

impl<'a, C, D, Chips, SrcCluster, SrcSlice, SrcOut, SrcIn, DstCluster, DstSlice, Outer, Inner, F>
    Op<(
        &'a Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>, F>,
        usize,
    )> for Transfer<VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>, Direct<Sub>>
where
    D: MaterializableScalar + VeScalar,
    Chips: M,
    SrcCluster: M,
    SrcSlice: M,
    SrcOut: M + 'static,
    SrcIn: M + 'static,
    DstCluster: M,
    DstSlice: M,
    Outer: M + 'static,
    Inner: M + 'static,
    F: ScaleFormat,
{
    type Output = VrfTensor<D, Chips, DstCluster, DstSlice, Pair<Outer, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (src, index): (
            &'a Scaled<C, DmTensor<D, Chips, SrcCluster, SrcSlice, Pair<SrcOut, SrcIn>>, F>,
            usize,
        ),
    ) -> Self::Output {
        Op::forward(self, device, (&src.scales, index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::scaled::Fp8Block;

    axes![Wide = 12288, Split = 4096, Dim = 4096];

    type Cl = m![2];
    type Sl = m![8, 32];

    fn check_chunk_op<Src, Dst>(device: &mut Device, src: &Src, index: usize) -> Dst
    where
        Transfer<Dst, Direct<Sub>>: for<'a> Op<(&'a Src, usize), Output = Dst>,
    {
        Op::forward(&Transfer::<Dst, Direct<Sub>>::new(), device, (src, index))
    }

    fn verify_instantiations(
        device: &mut Device,
        wide_codes: &DmTensor<f8e4m3, m![1], Cl, Sl, m![Wide % 768, Dim % 128]>,
        wide_scales: &DmTensor<f32, m![1], Cl, Sl, m![Wide % 768, Dim % 128 / 128]>,
        tall_codes: &DmTensor<f8e4m3, m![1], Cl, Sl, m![Dim % 256, Wide % 384]>,
        tall_scales: &DmTensor<f32, m![1], Cl, Sl, m![Dim % 256, Wide % 384 / 128]>,
        wide_scaled: &Scaled<
            DmTensor<f8e4m3, m![1], Cl, Sl, m![Wide % 768, Dim % 128]>,
            DmTensor<f32, m![1], Cl, Sl, m![Wide % 768, Dim % 128 / 128]>,
            Fp8Block,
        >,
        tall_scaled: &Scaled<
            DmTensor<f8e4m3, m![1], Cl, Sl, m![Dim % 256, Wide % 384]>,
            DmTensor<f32, m![1], Cl, Sl, m![Dim % 256, Wide % 384 / 128]>,
            Fp8Block,
        >,
    ) {
        type WideCodesDst =
            DmTensor<f8e4m3, m![1], Cl, Sl, m![Split % 256 / 128, (Split % 128, Dim % 128)]>;
        type WideScalesDst = DmTensor<f32, m![1], Cl, Sl, m![Split % 256 / 128, Split % 128]>;
        type TallCodesDst = DmTensor<f8e4m3, m![1], Cl, Sl, m![Dim % 256, Split % 128]>;
        type TallScalesDst = DmTensor<f32, m![1], Cl, Sl, m![Dim % 256, Split % 128 / 128]>;
        type WideTrfDst =
            TrfTensor<f8e4m3, m![1], Cl, Sl, m![Split % 256 / 128], m![Split % 128, Dim % 128]>;
        type WideVrfDst = VrfTensor<f32, m![1], Cl, Sl, m![Split % 256 / 128, Split % 128]>;
        type TallVrfDst = VrfTensor<f32, m![1], Cl, Sl, m![Dim % 256, Split % 128 / 128]>;

        const {
            assert!(
                <DmChunks<
                    m![Wide % 768, Dim % 128],
                    m![Split % 256 / 128, (Split % 128, Dim % 128)],
                > as M>::SIZE
                    == 3
            );
            assert!(
                <DmChunks<m![Dim % 256, Wide % 384], m![Dim % 256, Split % 128]> as M>::SIZE == 3
            );
            assert!(
                <DmChunks<
                    m![Wide % 768, Dim % 128 / 128],
                    m![Split % 256 / 128, Split % 128],
                > as M>::SIZE
                    == 3
            );
            assert!(
                <DmChunks<
                    m![Dim % 256, Wide % 384 / 128],
                    m![Dim % 256, Split % 128 / 128],
                > as M>::SIZE
                    == 3
            );
            assert!(<PackDiv<f32, m![Dim % 256], m![Split % 128 / 128]> as AxisName>::SIZE == 2);
            assert!(<FlitDiv<f32, m![Split % 128 / 128]> as AxisName>::SIZE == 1);
            assert!(<FlitDiv<f32, m![Split % 128]> as AxisName>::SIZE == 8);
            assert!(<FlitDiv<f8e4m3, m![Split % 128]> as AxisName>::SIZE == 32);
        }

        let _: WideCodesDst = check_chunk_op(device, wide_codes, 0);
        let _: WideScalesDst = check_chunk_op(device, wide_scales, 0);
        let _: TallCodesDst = check_chunk_op(device, tall_codes, 0);
        let _: TallScalesDst = check_chunk_op(device, tall_scales, 0);
        let _: Scaled<WideCodesDst, WideScalesDst, Fp8Block> =
            check_chunk_op(device, wide_scaled, 0);
        let _: Scaled<TallCodesDst, TallScalesDst, Fp8Block> =
            check_chunk_op(device, tall_scaled, 0);
        let _: WideTrfDst = check_chunk_op(device, wide_codes, 0);
        let _: WideVrfDst = check_chunk_op(device, wide_scales, 0);
        let _: TallVrfDst = check_chunk_op(device, tall_scales, 0);
        let _: Scaled<WideTrfDst, WideVrfDst, Fp8Block> = check_chunk_op(device, wide_scaled, 0);
    }

    /// In-slice chunked DM/TRF/VRF and Scaled transfers instantiate for flit-aligned and scalar-inner layouts.
    #[test]
    fn instantiates_chunked_dm_transfers() {
        let _ = verify_instantiations;
    }

    #[derive(Clone, Debug)]
    struct SpillGroups;
    impl AxisName for SpillGroups {
        const NAME: Ident = Ident::new("SpillGroups");
        const SIZE: usize = 8;
    }

    fn verify_scaled_hbm_row_tile_spill(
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
        use crate::schedule::sequencer::EmptyTensor;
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
        let buf = SpillHbm::empty();
        let written = Transfer::<SpillHbm, Tdma>::new().forward(device, (buf, 0, src_256));
        let _: Bcast64 = Transfer::<Bcast64, Tdma>::new().forward(device, (&written, 0));
    }

    #[derive(Clone, Debug)]
    struct SpillCap;
    impl AxisName for SpillCap {
        const NAME: Ident = Ident::new("SpillCap");
        const SIZE: usize = 1024;
    }

    #[derive(Clone, Debug)]
    struct Spill256;
    impl AxisName for Spill256 {
        const NAME: Ident = Ident::new("Spill256");
        const SIZE: usize = 256;
    }

    #[derive(Clone, Debug)]
    struct Spill64;
    impl AxisName for Spill64 {
        const NAME: Ident = Ident::new("Spill64");
        const SIZE: usize = 64;
    }

    /// Runtime-axis Scaled HBM spill supports empty declaration, 256-row write, and 64-row broadcast read.
    #[test]
    fn instantiates_scaled_hbm_row_tile_spill() {
        let _ = verify_scaled_hbm_row_tile_spill;
    }
}
