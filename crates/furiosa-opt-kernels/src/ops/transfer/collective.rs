//! Transfers between clusters ([`ClusterSwap`]) and between chips ([`AllGather`], [`AllToAll`],
//! [`Peer`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Transfer;
use crate::Module;
use crate::ops::method::{self, Pdma, Tdma, TransferMethod};
use crate::tensor::map::{ConstMapping, SizeOf};

pub use peer::{ChipPermutation, Cross4, Peer, Swap2, Swap4};

mod peer;

/// One copy on each of as many chips as `Chips` has.
type EveryChip<Chips> = Resize<Broadcast<8>, Symbol<SizeOf<Chips>>>;

/// Pure cross-cluster SRAM exchange (`cluster_swap`); compose with `Add` to reduce.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct ClusterSwap;

/// Cross-chip `DM -> Broadcast<N> HBM` all-gather via `Transport` (`Tdma` or `Pdma`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct AllGather<Transport = Tdma>(PhantomData<Transport>);

/// Cross-chip all-to-all exchange via `Transport` (`Tdma` or `Pdma`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct AllToAll<Transport = Tdma>(PhantomData<Transport>);

impl method::sealed::Sealed for ClusterSwap {}
impl method::sealed::Sealed for AllGather<Tdma> {}
impl method::sealed::Sealed for AllGather<Pdma> {}
impl method::sealed::Sealed for AllToAll<Tdma> {}
impl method::sealed::Sealed for AllToAll<Pdma> {}

impl TransferMethod for ClusterSwap {}
impl TransferMethod for AllGather<Tdma> {}
impl TransferMethod for AllGather<Pdma> {}
impl TransferMethod for AllToAll<Tdma> {}
impl TransferMethod for AllToAll<Pdma> {}

/// Runtime-offset fixed-length row window `[offset..offset + LEN]` for looped HBM collectives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileWindow<const LEN: usize>(pub usize);

impl<D, Chips, Cluster, Slice, SrcElem, DstElem>
    Module<&DmTensor<D, Chips, Cluster, Slice, SrcElem>>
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

impl<D, SrcChips, Cluster, Slice, Elem, DstChips, HbmElem>
    Module<&DmTensor<D, SrcChips, Cluster, Slice, Elem>>
    for Transfer<HbmTensor<D, DstChips, HbmElem>, AllGather<Tdma>>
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
            gather_hbm::<_, _, _, _, _, _, _, HbmElem>(device, input, &mut dst);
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
            gather_hbm::<_, _, _, _, _, _, _, Joined<SrcChips, Cluster, Slice, Elem, HbmElem>>(
                device, input, &mut dst,
            );
        }
        dst
    }
}

impl<D, SrcChips, SrcElem, DstChips, HbmElem, E> Module<&HbmTensor<D, SrcChips, SrcElem>>
    for Transfer<HbmTensor<D, DstChips, HbmElem>, AllGather<E>>
where
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    SrcElem: ConstMapping + 'static,
    DstChips: ConstMapping,
    HbmElem: ConstMapping + 'static,
    E: HbmDma,
    AllGather<E>: TransferMethod,
{
    type Output = HbmTensor<D, DstChips, HbmElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, SrcChips, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
                "AllGather chip count must match destination width"
            );
        }
        let mut dst = HbmTensor::new();
        if const { HbmElem::MAP.contains_map(SrcChips::MAP) } {
            hbm_gather::<E, _, _, _, _, _, HbmElem>(device, input, &mut dst);
        } else {
            type Joined<X, E, H> = m![
                { H } / ({ Symbol<JoinTail<X, Broadcast<1>, Broadcast<1>, E, H>> }),
                { X },
                ({ Symbol<JoinAxis<X, Broadcast<1>, Broadcast<1>, E, H>> })
                    % ({ Symbol<JoinHalf<X, Broadcast<1>, Broadcast<1>, E, H>> }),
                { H } % ({ Symbol<JoinInner<X, Broadcast<1>, Broadcast<1>, E, H>> })
            ];
            const {
                let tail = JoinTail::<SrcChips, Broadcast<1>, Broadcast<1>, SrcElem, HbmElem>::SIZE;
                assert!(
                    tail > 0
                        && HbmElem::SIZE.is_multiple_of(tail)
                        && JoinHalf::<SrcChips, Broadcast<1>, Broadcast<1>, SrcElem, HbmElem>::SIZE
                            > 0,
                    "AllGather [Outer, SrcChips, Half, Inner] -> Full join must preserve HBM element volume"
                );
            }
            hbm_gather::<E, _, _, _, _, _, Joined<SrcChips, SrcElem, HbmElem>>(
                device, input, &mut dst,
            );
        }
        dst
    }
}

impl<'a, D, SrcChips, DstChips, Rows, Tile, Inner, E, Gathered, const LEN: usize>
    Module<(
        &'a HbmTensor<D, SrcChips, Pair<Symbol<Rows>, Inner>>,
        TileWindow<LEN>,
    )> for Transfer<HbmTensor<D, DstChips, Pair<Gathered, Pair<Symbol<Tile>, Inner>>>, AllGather<E>>
where
    D: MaterializableScalar,
    SrcChips: M + 'static,
    DstChips: M,
    Gathered: M,
    Rows: AxisName,
    Tile: AxisName,
    Inner: M,
    E: HbmDma,
    AllGather<E>: TransferMethod,
{
    type Output = HbmTensor<D, DstChips, Pair<Gathered, Pair<Symbol<Tile>, Inner>>>;

    /// Gathers row tile `.0` of `LEN` rows from every chip.
    fn forward(
        &self,
        device: &mut Device,
        (src, TileWindow(tile)): (
            &'a HbmTensor<D, SrcChips, Pair<Symbol<Rows>, Inner>>,
            TileWindow<LEN>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2
                    && DstChips::SIZE == SrcChips::SIZE
                    && Gathered::SIZE == SrcChips::SIZE,
                "AllGather chip count must match destination width"
            );
            assert!(
                Tile::SIZE == LEN && Rows::SIZE.is_multiple_of(LEN),
                "AllGather row tile must divide the source rows"
            );
        }
        let mut dst = Self::Output::new();
        // SAFETY: Rows divides by Tile; preserves exact element count and row-major order.
        let from = unsafe {
            src.view()
                .reshape::<SrcChips, m![Rows / Tile, Tile, { Inner }]>()
        }
        .tile::<m![Rows / Tile], 1, m![
            Rows / Tile = 1 # (Rows / Tile),
            Tile,
            { Inner }
        ]>(tile);
        // SAFETY: every destination chip receives all source chips' tiles.
        let to = unsafe {
            dst.view_mut()
                .reshape::<EveryChip<SrcChips>, m![{ SrcChips }, Tile, { Inner }]>()
        };
        E::copy(device, from, to);
        dst
    }
}

impl<D, SrcChips, DstChips, Inner, E> Module<&HbmTensor<D, SrcChips, Pair<DstChips, Inner>>>
    for Transfer<HbmTensor<D, DstChips, Pair<SrcChips, Inner>>, AllToAll<E>>
where
    D: MaterializableScalar,
    SrcChips: M + 'static,
    DstChips: M,
    Inner: M,
    E: HbmDma,
    AllToAll<E>: TransferMethod,
{
    type Output = HbmTensor<D, DstChips, Pair<SrcChips, Inner>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<D, SrcChips, Pair<DstChips, Inner>>,
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
                "AllToAll requires matching multi-chip source and destination axes"
            );
        }
        let mut dst = Self::Output::new();
        E::copy(device, input.view(), dst.view_mut());
        dst
    }
}

#[derive(Clone, Debug)]
struct JoinAxis<X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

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

#[derive(Clone, Debug)]
struct JoinHalf<X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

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

#[derive(Clone, Debug)]
struct JoinInner<X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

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

#[derive(Clone, Debug)]
struct JoinTail<X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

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

trait HbmDma: TransferMethod {
    fn copy<D: MaterializableScalar, SX: M, SE: M, DX: M, DE: M>(
        device: &mut Device,
        src: HbmTensorView<'_, D, SX, SE>,
        dst: HbmTensorViewMut<'_, D, DX, DE>,
    );
}

impl HbmDma for Tdma {
    fn copy<D: MaterializableScalar, SX: M, SE: M, DX: M, DE: M>(
        device: &mut Device,
        src: HbmTensorView<'_, D, SX, SE>,
        dst: HbmTensorViewMut<'_, D, DX, DE>,
    ) {
        src.to_hbm_view(&mut device.tdma, dst);
    }
}

impl HbmDma for Pdma {
    fn copy<D: MaterializableScalar, SX: M, SE: M, DX: M, DE: M>(
        device: &mut Device,
        src: HbmTensorView<'_, D, SX, SE>,
        dst: HbmTensorViewMut<'_, D, DX, DE>,
    ) {
        src.to_hbm_view(&mut device.pdma, dst);
    }
}

const fn resolve_join<
    SrcChips: ConstMapping + 'static,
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

fn gather_hbm<D, SrcChips, Cluster, Slice, Elem, DstChips, DstElem, ViewElem>(
    device: &mut Device,
    input: &DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    dst: &mut HbmTensor<D, DstChips, DstElem>,
) where
    D: MaterializableScalar,
    SrcChips: M + 'static,
    Cluster: M,
    Slice: M,
    Elem: M,
    DstChips: M,
    DstElem: M,
    ViewElem: M,
{
    // SAFETY: every destination chip receives all source chips' parts.
    let view = unsafe { dst.view_mut().reshape::<EveryChip<SrcChips>, ViewElem>() };
    input.view().to_hbm_view(&mut device.tdma, view);
}

fn hbm_gather<E, D, SrcChips, SrcElem, DstChips, DstElem, ViewElem>(
    device: &mut Device,
    input: &HbmTensor<D, SrcChips, SrcElem>,
    dst: &mut HbmTensor<D, DstChips, DstElem>,
) where
    E: HbmDma,
    D: MaterializableScalar,
    SrcChips: M + 'static,
    SrcElem: M,
    DstChips: M,
    DstElem: M,
    ViewElem: M,
{
    // SAFETY: every destination chip receives all source chips' parts.
    let view = unsafe { dst.view_mut().reshape::<EveryChip<SrcChips>, ViewElem>() };
    E::copy(device, input.view(), view);
}
