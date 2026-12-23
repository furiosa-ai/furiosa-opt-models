//! Pure cross-cluster SRAM exchange (`ClusterSwap`), compact HBM multicast (`HbmMulticast`),
//! and cross-chip `DM -> HBM` all-gather (`AllGather`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::map::ConstMapping;
use super::tile::{DisjointTileAxis, DisjointTileRows};
use super::{Transfer, check_dm_bounds};
use crate::Op;
use crate::ops::method::{AllGather, ClusterSwap, HbmMulticast};

impl<D, Chips, Cluster, Slice, SrcElem, DstElem> Op<&DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Transfer<DmTensor<D, Chips, Cluster, Slice, DstElem>, ClusterSwap>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    DstElem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                Cluster::SIZE == 2,
                "ClusterSwap requires exactly 2 clusters"
            );
        }
        input.view().cluster_swap().to_dm(&mut device.tdma)
    }
}

impl<D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, DstElem>
    Op<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
    for Transfer<DmTensor<D, Chips, DstCluster, DstSlice, DstElem>, HbmMulticast>
where
    D: MaterializableScalar,
    Chips: M,
    SrcCluster: M,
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
        input: &DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>,
    ) -> Self::Output {
        check_dm_bounds::<DstCluster, DstSlice>();
        let staged: HbmTensor<D, Chips, m![{ SrcCluster }, { SrcSlice }, { SrcElem }]> =
            input.to_hbm(&mut device.tdma);
        staged.to_dm(&mut device.tdma)
    }
}

const fn resolve_join<
    SrcChips: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    HbmElem: ConstMapping,
>() -> (Ident, usize, usize, usize) {
    if HbmElem::MAP.contains_map(SrcChips::MAP) {
        return (Ident::new("Half"), 1, 1, 1);
    }
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.join_axis(HbmElem::MAP, SrcChips::SIZE) {
        Some(found) => found,
        None => (Ident::new("Half"), 1, 1, 1),
    }
}

struct JoinAxis<X, C, S, E, H>(PhantomData<fn() -> (X, C, S, E, H)>);
impl<X, C, S, E, H> Clone for JoinAxis<X, C, S, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, H> core::fmt::Debug for JoinAxis<X, C, S, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("JoinAxis")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for JoinAxis<X, C, S, E, H>
{
    const NAME: Ident = resolve_join::<X, C, S, E, H>().0;
    const SIZE: usize = resolve_join::<X, C, S, E, H>().1;
}

struct JoinHalf<X, C, S, E, H>(PhantomData<fn() -> (X, C, S, E, H)>);
impl<X, C, S, E, H> Clone for JoinHalf<X, C, S, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, H> core::fmt::Debug for JoinHalf<X, C, S, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("JoinHalf")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for JoinHalf<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("JoinHalf");
    const SIZE: usize = resolve_join::<X, C, S, E, H>().2;
}

struct JoinInner<X, C, S, E, H>(PhantomData<fn() -> (X, C, S, E, H)>);
impl<X, C, S, E, H> Clone for JoinInner<X, C, S, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, H> core::fmt::Debug for JoinInner<X, C, S, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("JoinInner")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for JoinInner<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("JoinInner");
    const SIZE: usize = resolve_join::<X, C, S, E, H>().3;
}

struct JoinTail<X, C, S, E, H>(PhantomData<fn() -> (X, C, S, E, H)>);
impl<X, C, S, E, H> Clone for JoinTail<X, C, S, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, H> core::fmt::Debug for JoinTail<X, C, S, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("JoinTail")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for JoinTail<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("JoinTail");
    const SIZE: usize =
        X::SIZE * JoinHalf::<X, C, S, E, H>::SIZE * JoinInner::<X, C, S, E, H>::SIZE;
}

struct GatherFullRows<X, C, S, E, I>(PhantomData<fn() -> (X, C, S, E, I)>);
impl<X, C, S, E, I> Clone for GatherFullRows<X, C, S, E, I> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, I> core::fmt::Debug for GatherFullRows<X, C, S, E, I> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("GatherFullRows")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    I: ConstMapping + 'static,
> AxisName for GatherFullRows<X, C, S, E, I>
{
    const NAME: Ident = Ident::new("GatherFullRows");
    const SIZE: usize = X::SIZE * DisjointTileRows::<C, S, E, I>::SIZE;
}

fn gather_into_hbm<D, SrcChips, Cluster, Slice, Elem, DstChips, DstElem, ViewElem>(
    device: &mut Device,
    input: &DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    dst: &mut HbmTensor<D, DstChips, DstElem>,
) where
    D: MaterializableScalar,
    SrcChips: M,
    Cluster: M,
    Slice: M,
    Elem: M,
    DstChips: M,
    DstElem: M,
    ViewElem: M,
{
    match const { SrcChips::SIZE } {
        2 => {
            // SAFETY: SrcChips::SIZE == DstChips::SIZE == 2; Broadcast<2> emits 2-chip AllGather.
            let view = unsafe { dst.view_mut().reshape::<Broadcast<2>, ViewElem>() };
            input.view().to_hbm_view(&mut device.tdma, view);
        }
        4 => {
            // SAFETY: SrcChips::SIZE == DstChips::SIZE == 4; Broadcast<4> emits 4-chip AllGather.
            let view = unsafe { dst.view_mut().reshape::<Broadcast<4>, ViewElem>() };
            input.view().to_hbm_view(&mut device.tdma, view);
        }
        8 => {
            // SAFETY: SrcChips::SIZE == DstChips::SIZE == 8; Broadcast<8> emits 8-chip AllGather.
            let view = unsafe { dst.view_mut().reshape::<Broadcast<8>, ViewElem>() };
            input.view().to_hbm_view(&mut device.tdma, view);
        }
        _ => panic!("AllGather supports 2, 4, or 8 chips"),
    }
}

fn gather_into_tile<D, SrcChips, DstChips, Cap, Inner, Cluster, Slice, Elem>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
    index: usize,
    src: &DmTensor<D, SrcChips, Cluster, Slice, Elem>,
) where
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    DstChips: ConstMapping,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
{
    type HalfAxis<C, S, E, I> = Symbol<DisjointTileAxis<C, S, E, I>>;
    type HalfRows<C, S, E, I> = Symbol<DisjointTileRows<C, S, E, I>>;
    type FullRows<X, C, S, E, I> = Symbol<GatherFullRows<X, C, S, E, I>>;
    type GatheredShape<Cap, X, C, S, E, I> = m![
        Cap / ({ FullRows<X, C, S, E, I> }),
        { X },
        ({ HalfAxis<C, S, E, I> }) % ({ HalfRows<C, S, E, I> }),
        { I }
    ];
    type GatheredTile<Cap, X, C, S, E, I> = m![
        Cap / ({ FullRows<X, C, S, E, I> }) = 1 #{!} (Cap / ({ FullRows<X, C, S, E, I> })),
        { X },
        ({ HalfAxis<C, S, E, I> }) % ({ HalfRows<C, S, E, I> }),
        { I }
    ];

    const {
        assert!(
            SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
            "tiled AllGather requires >= 2 chips with matching destination chip count"
        );
        let full = GatherFullRows::<SrcChips, Cluster, Slice, Elem, Inner>::SIZE;
        assert!(
            full > 0 && Cap::SIZE.is_multiple_of(full),
            "tiled AllGather HBM capacity must divide by gathered tile rows"
        );
    }
    let tile =
        index % const { Cap::SIZE / GatherFullRows::<SrcChips, Cluster, Slice, Elem, Inner>::SIZE };
    type GShape<Cap, X, C, S, E, I> = GatheredShape<Cap, X, C, S, E, I>;
    match const { SrcChips::SIZE } {
        2 => {
            // SAFETY: Cap divides by gathered tile rows; Broadcast<2> emits 2-chip tiled AllGather.
            let view = unsafe {
                dst.view_mut()
                    .reshape::<Broadcast<2>, GShape<Cap, SrcChips, Cluster, Slice, Elem, Inner>>()
            }
            .tile::<
                m![Cap / ({ FullRows<SrcChips, Cluster, Slice, Elem, Inner> })],
                1,
                GatheredTile<Cap, SrcChips, Cluster, Slice, Elem, Inner>,
            >(tile);
            src.view().to_hbm_view(&mut device.tdma, view);
        }
        4 => {
            // SAFETY: Cap divides by gathered tile rows; Broadcast<4> emits 4-chip tiled AllGather.
            let view = unsafe {
                dst.view_mut()
                    .reshape::<Broadcast<4>, GShape<Cap, SrcChips, Cluster, Slice, Elem, Inner>>()
            }
            .tile::<
                m![Cap / ({ FullRows<SrcChips, Cluster, Slice, Elem, Inner> })],
                1,
                GatheredTile<Cap, SrcChips, Cluster, Slice, Elem, Inner>,
            >(tile);
            src.view().to_hbm_view(&mut device.tdma, view);
        }
        8 => {
            // SAFETY: Cap divides by gathered tile rows; Broadcast<8> emits 8-chip tiled AllGather.
            let view = unsafe {
                dst.view_mut()
                    .reshape::<Broadcast<8>, GShape<Cap, SrcChips, Cluster, Slice, Elem, Inner>>()
            }
            .tile::<
                m![Cap / ({ FullRows<SrcChips, Cluster, Slice, Elem, Inner> })],
                1,
                GatheredTile<Cap, SrcChips, Cluster, Slice, Elem, Inner>,
            >(tile);
            src.view().to_hbm_view(&mut device.tdma, view);
        }
        _ => panic!("AllGather supports 2, 4, or 8 chips"),
    }
}

impl<D, SrcChips, Cluster, Slice, Elem, DstChips, HbmElem>
    Op<&DmTensor<D, SrcChips, Cluster, Slice, Elem>>
    for Transfer<HbmTensor<D, DstChips, HbmElem>, AllGather>
where
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    DstChips: ConstMapping,
    HbmElem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, DstChips, HbmElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
                "AllGather chip count must match destination width"
            );
        }
        let mut dst = HbmTensor::new();
        if const { HbmElem::MAP.contains_map(SrcChips::MAP) } {
            gather_into_hbm::<_, _, _, _, _, _, _, HbmElem>(device, input, &mut dst);
        } else {
            type Joined<X, C, S, E, H> = m![
                { H } / ({ Symbol<JoinTail<X, C, S, E, H>> }),
                { X },
                ({ Symbol<JoinAxis<X, C, S, E, H>> }) % ({ Symbol<JoinHalf<X, C, S, E, H>> }),
                { H } % ({ Symbol<JoinInner<X, C, S, E, H>> })
            ];
            const {
                let tail = JoinTail::<SrcChips, Cluster, Slice, Elem, HbmElem>::SIZE;
                assert!(
                    tail > 0
                        && HbmElem::SIZE.is_multiple_of(tail)
                        && JoinHalf::<SrcChips, Cluster, Slice, Elem, HbmElem>::SIZE > 0,
                    "AllGather [Outer, SrcChips, Half, Inner] -> Full join must preserve HBM element volume"
                );
            }
            gather_into_hbm::<_, _, _, _, _, _, _, Joined<SrcChips, Cluster, Slice, Elem, HbmElem>>(
                device, input, &mut dst,
            );
        }
        dst
    }
}

impl<'a, D, SrcChips, DstChips, Cap, Inner, Cluster, Slice, Elem>
    Op<(
        HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>, AllGather>
where
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    DstChips: ConstMapping,
    Cap: AxisName,
    Inner: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
{
    type Output = HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, SrcChips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        gather_into_tile(device, &mut dst, index, src);
        dst
    }
}
