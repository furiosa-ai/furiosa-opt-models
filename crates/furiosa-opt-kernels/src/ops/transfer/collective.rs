//! Cross-cluster exchange (`ClusterSwap`), compact HBM multicast (`HbmMulticast`), cross-chip
//! collectives (`AllGather`, `AllToAll`, `ReduceScatter`, `SlicePrefix`), per-chip SRAM slicing
//! (`ChipSlice`), and static inter-chip permutations (`Peer<P, Dst, Method>`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::tile::{ChipShard, DisjointTileAxis, DisjointTileRows};
use super::{Transfer, check_dm_bounds};
use crate::Module;
use crate::ops::method::{self, Pdma, Tdma, TransferMethod};
use crate::ops::pointwise::{Flat, Float, add::Term};
use crate::tensor::map::{ConstMapping, SizeOf};

const MAX_SLICE_CHIPS: usize = 8;

type PeerMarker<P, Dst, Method> = PhantomData<fn() -> (P, Dst, Method)>;
type AxisMarker<A, B, C, D, E> = PhantomData<fn() -> (A, B, C, D, E)>;
type PairMarker<A, B> = PhantomData<fn() -> (A, B)>;
type TriMarker<A, B, C> = PhantomData<fn() -> (A, B, C)>;
/// One copy on each of as many chips as `Chips` has.
type EveryChip<Chips> = Resize<Broadcast<8>, Symbol<SizeOf<Chips>>>;

mod sealed {
    pub trait Sealed {}
}

/// Compact HBM write followed by multicast TDMA read across clusters and slices.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct HbmMulticast;

/// Pure cross-cluster SRAM exchange (`cluster_swap`); compose with `Add` to reduce.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct ClusterSwap;

/// Per-chip axis-slice SRAM redistribution (`chip_slice`, or fused `chip_shuffle + chip_slice`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct ChipSlice;

/// Cross-chip `DM -> Broadcast<N> HBM` all-gather via `Transport` (`Tdma` or `Pdma`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct AllGather<Transport = Tdma>(PhantomData<Transport>);

impl<Transport> AllGather<Transport> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Cross-chip all-to-all exchange via `Transport` (`Tdma` or `Pdma`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct AllToAll<Transport = Tdma>(PhantomData<Transport>);

impl<Transport> AllToAll<Transport> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Cross-chip reduce-scatter via `Transport` (`Tdma` or `Pdma`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct ReduceScatter<Transport = Tdma>(PhantomData<Transport>);

impl<Transport> ReduceScatter<Transport> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl method::sealed::Sealed for HbmMulticast {}
impl method::sealed::Sealed for ClusterSwap {}
impl method::sealed::Sealed for ChipSlice {}
impl method::sealed::Sealed for AllGather<Tdma> {}
impl method::sealed::Sealed for AllGather<Pdma> {}
impl method::sealed::Sealed for AllToAll<Tdma> {}
impl method::sealed::Sealed for AllToAll<Pdma> {}
impl method::sealed::Sealed for ReduceScatter<Tdma> {}
impl method::sealed::Sealed for ReduceScatter<Pdma> {}

impl TransferMethod for HbmMulticast {}
impl TransferMethod for ClusterSwap {}
impl TransferMethod for ChipSlice {}
impl TransferMethod for AllGather<Tdma> {}
impl TransferMethod for AllGather<Pdma> {}
impl TransferMethod for AllToAll<Tdma> {}
impl TransferMethod for AllToAll<Pdma> {}
impl TransferMethod for ReduceScatter<Tdma> {}
impl TransferMethod for ReduceScatter<Pdma> {}

/// Compile-time validated static chip permutation (`order[dst_chip] = src_chip`).
pub trait ChipPermutation: sealed::Sealed + Copy + Default + 'static {
    const CHIPS: usize;
    const ORDER: &'static [usize];

    fn hbm_shuffle<D, Chips, Elem, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem>
    where
        D: MaterializableScalar,
        Chips: M,
        Elem: M;

    fn dm_shuffle<D, Chips, Cluster, Slice, SrcElem, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M;

    fn dm_shuffle_slice<D, Chips, Cluster, Slice, SrcElem, AxisToSlice, DstElem>(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem>
    where
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M;
}

/// Four-chip cross-pair swap `[2, 3, 0, 1]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Cross4;

/// Four-chip cyclic shift `[1, 2, 3, 0]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Ring4;

/// Four-chip reverse cyclic shift `[3, 0, 1, 2]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct RevRing4;

/// Two-chip peer swap `[1, 0]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Swap2;

/// Four-chip adjacent-pair swap `[1, 0, 3, 2]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Swap4;

impl sealed::Sealed for Cross4 {}
impl sealed::Sealed for Ring4 {}
impl sealed::Sealed for RevRing4 {}
impl sealed::Sealed for Swap2 {}
impl sealed::Sealed for Swap4 {}

impl ChipPermutation for Cross4 {
    const CHIPS: usize = 4;
    const ORDER: &'static [usize] = &[2, 3, 0, 1];

    fn hbm_shuffle<D: MaterializableScalar, Chips: M, Elem: M, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem> {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[2, 3, 0, 1])
    }

    fn dm_shuffle<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        input.view().chip_shuffle([2, 3, 0, 1]).to_dm(dma)
    }

    fn dm_shuffle_slice<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        shuffle_slice::<4, _, _, _, _, _, AxisToSlice, _>(input, dma, [2, 3, 0, 1])
    }
}

impl ChipPermutation for Ring4 {
    const CHIPS: usize = 4;
    const ORDER: &'static [usize] = &[1, 2, 3, 0];

    fn hbm_shuffle<D: MaterializableScalar, Chips: M, Elem: M, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem> {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[1, 2, 3, 0])
    }

    fn dm_shuffle<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        input.view().chip_shuffle([1, 2, 3, 0]).to_dm(dma)
    }

    fn dm_shuffle_slice<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        shuffle_slice::<4, _, _, _, _, _, AxisToSlice, _>(input, dma, [1, 2, 3, 0])
    }
}

impl ChipPermutation for RevRing4 {
    const CHIPS: usize = 4;
    const ORDER: &'static [usize] = &[3, 0, 1, 2];

    fn hbm_shuffle<D: MaterializableScalar, Chips: M, Elem: M, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem> {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[3, 0, 1, 2])
    }

    fn dm_shuffle<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        input.view().chip_shuffle([3, 0, 1, 2]).to_dm(dma)
    }

    fn dm_shuffle_slice<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        shuffle_slice::<4, _, _, _, _, _, AxisToSlice, _>(input, dma, [3, 0, 1, 2])
    }
}

impl ChipPermutation for Swap2 {
    const CHIPS: usize = 2;
    const ORDER: &'static [usize] = &[1, 0];

    fn hbm_shuffle<D: MaterializableScalar, Chips: M, Elem: M, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem> {
        input.view().hbm_chip_shuffle::<2, DMA>(dma, &[1, 0])
    }

    fn dm_shuffle<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        input.view().chip_shuffle([1, 0]).to_dm(dma)
    }

    fn dm_shuffle_slice<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        shuffle_slice::<2, _, _, _, _, _, AxisToSlice, _>(input, dma, [1, 0])
    }
}

impl ChipPermutation for Swap4 {
    const CHIPS: usize = 4;
    const ORDER: &'static [usize] = &[1, 0, 3, 2];

    fn hbm_shuffle<D: MaterializableScalar, Chips: M, Elem: M, const DMA: Dma>(
        input: &HbmTensor<D, Chips, Elem>,
        dma: &mut DmaContext<{ DMA }>,
    ) -> HbmTensor<D, Chips, Elem> {
        input.view().hbm_chip_shuffle::<4, DMA>(dma, &[1, 0, 3, 2])
    }

    fn dm_shuffle<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        input.view().chip_shuffle([1, 0, 3, 2]).to_dm(dma)
    }

    fn dm_shuffle_slice<
        D: MaterializableScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        SrcElem: M,
        AxisToSlice: M,
        DstElem: M,
    >(
        input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
        dma: &mut DmaContext<{ Dma::Tensor }>,
    ) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
        shuffle_slice::<4, _, _, _, _, _, AxisToSlice, _>(input, dma, [1, 0, 3, 2])
    }
}

/// Row-slice selector `[OFF..OFF + LEN]` for split-window HBM collectives.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct SlicePrefix<const OFF: usize, const LEN: usize>;

/// Runtime-offset fixed-length row window `[offset..offset + LEN]` for looped HBM collectives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileWindow<const LEN: usize>(pub usize);

/// Pure inter-chip permutation (`Tdma` DM->DM, `Pdma` HBM->HBM, or `ChipSlice` fused DM half-shard).
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Peer<Permutation, Dst, Method: TransferMethod = Tdma>(
    PeerMarker<Permutation, Dst, Method>,
);

impl<Permutation: ChipPermutation, Dst, Method: TransferMethod> Peer<Permutation, Dst, Method> {
    pub const fn new() -> Self {
        const {
            assert!(
                valid_permutation(Permutation::ORDER, Permutation::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
        }
        Self(PhantomData)
    }
}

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

impl<D, Chips, SrcCluster, SrcSlice, SrcElem, DstCluster, DstSlice, DstElem>
    Module<&DmTensor<D, Chips, SrcCluster, SrcSlice, SrcElem>>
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

const fn resolve_split_outer<
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    H: ConstMapping,
>() -> (Ident, usize, usize, usize, usize) {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.split_outer_join(H::MAP, X::SIZE) {
        Some(found) => found,
        None => (Ident::new("SplitOuter"), 1, 1, 1, 1),
    }
}

const fn is_split_outer_join<
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    H: ConstMapping,
>() -> bool {
    E::MAP
        .concat(S::MAP)
        .concat(C::MAP)
        .split_outer_join(H::MAP, X::SIZE)
        .is_some()
}

struct OuterAxis<X, C, S, E, H>(AxisMarker<X, C, S, E, H>);
impl<X, C, S, E, H> Clone for OuterAxis<X, C, S, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, H> core::fmt::Debug for OuterAxis<X, C, S, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("OuterAxis")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for OuterAxis<X, C, S, E, H>
{
    const NAME: Ident = resolve_split_outer::<X, C, S, E, H>().0;
    const SIZE: usize = resolve_split_outer::<X, C, S, E, H>().1;
}

struct OuterHalf<X, C, S, E, H>(AxisMarker<X, C, S, E, H>);
impl<X, C, S, E, H> Clone for OuterHalf<X, C, S, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, H> core::fmt::Debug for OuterHalf<X, C, S, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("OuterHalf")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for OuterHalf<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("OuterHalf");
    const SIZE: usize = resolve_split_outer::<X, C, S, E, H>().2;
}

struct OuterChunk<X, C, S, E, H>(AxisMarker<X, C, S, E, H>);
impl<X, C, S, E, H> Clone for OuterChunk<X, C, S, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, H> core::fmt::Debug for OuterChunk<X, C, S, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("OuterChunk")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for OuterChunk<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("OuterChunk");
    const SIZE: usize = resolve_split_outer::<X, C, S, E, H>().3;
}

struct OuterRest<X, C, S, E, H>(AxisMarker<X, C, S, E, H>);
impl<X, C, S, E, H> Clone for OuterRest<X, C, S, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}
impl<X, C, S, E, H> core::fmt::Debug for OuterRest<X, C, S, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("OuterRest")
    }
}
impl<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for OuterRest<X, C, S, E, H>
{
    const NAME: Ident = Ident::new("OuterRest");
    const SIZE: usize = resolve_split_outer::<X, C, S, E, H>().4;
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
        } else if const { is_split_outer_join::<SrcChips, Cluster, Slice, Elem, HbmElem>() } {
            type SplitJoined<X, C, S, E, H> = m![
                { X },
                ({ Symbol<OuterAxis<X, C, S, E, H>> })
                    % ({ Symbol<OuterHalf<X, C, S, E, H>> })
                    / ({ Symbol<OuterChunk<X, C, S, E, H>> }),
                { H } % ({ Symbol<OuterRest<X, C, S, E, H>> })
            ];
            gather_hbm::<_, _, _, _, _, _, _, SplitJoined<SrcChips, Cluster, Slice, Elem, HbmElem>>(
                device, input, &mut dst,
            );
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

impl<'a, D, SrcChips, DstChips, Cap, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>, AllGather<Tdma>>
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
        gather_tile(device, &mut dst, index, src);
        dst
    }
}

impl<'a, D, SrcChips, DstChips, Cap, Inner, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
        usize,
        &'a DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>, AllGather<Pdma>>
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

    /// Stages each chip's half of tile `.1` in its own HBM, then copies it to every chip.
    fn forward(
        &self,
        device: &mut Device,
        (mut dst, index, src): (
            HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
            usize,
            &'a DmTensor<D, SrcChips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
                "tiled AllGather requires >= 2 chips with matching destination chip count"
            );
        }
        let tile = index % Cap::SIZE;
        if const { is_split_outer_join::<SrcChips, Cluster, Slice, Elem, Inner>() } {
            type Half<X, C, S, E, H> = m![
                ({ Symbol<OuterAxis<X, C, S, E, H>> })
                    % ({ Symbol<OuterHalf<X, C, S, E, H>> })
                    / ({ Symbol<OuterChunk<X, C, S, E, H>> }),
                { H } % ({ Symbol<OuterRest<X, C, S, E, H>> })
            ];
            type Full<X, C, S, E, H> = m![{ X }, { Half<X, C, S, E, H> }];
            let mut half: HbmTensor<D, SrcChips, Half<SrcChips, Cluster, Slice, Elem, Inner>> =
                HbmTensor::new();
            src.view().to_hbm_view(&mut device.tdma, half.view_mut());
            // SAFETY: every chip receives all halves; `Cap` tiles are disjoint.
            let view = unsafe {
                dst.view_mut().reshape::<
                    EveryChip<SrcChips>,
                    m![Cap, { Full<SrcChips, Cluster, Slice, Elem, Inner> }],
                >()
            }
            .tile::<m![Cap], 1, m![
                Cap = 1 #{!} Cap,
                { Full<SrcChips, Cluster, Slice, Elem, Inner> }
            ]>(tile);
            half.view().to_hbm_view(&mut device.pdma, view);
        } else {
            type Half<X, C, S, E, H> = m![
                { H } / ({ Symbol<JoinTail<X, C, S, E, H>> }),
                ({ Symbol<JoinAxis<X, C, S, E, H>> }) % ({ Symbol<JoinHalf<X, C, S, E, H>> }),
                { H } % ({ Symbol<JoinInner<X, C, S, E, H>> })
            ];
            type Full<X, C, S, E, H> = m![
                { H } / ({ Symbol<JoinTail<X, C, S, E, H>> }),
                { X },
                ({ Symbol<JoinAxis<X, C, S, E, H>> }) % ({ Symbol<JoinHalf<X, C, S, E, H>> }),
                { H } % ({ Symbol<JoinInner<X, C, S, E, H>> })
            ];
            let mut half: HbmTensor<D, SrcChips, Half<SrcChips, Cluster, Slice, Elem, Inner>> =
                HbmTensor::new();
            src.view().to_hbm_view(&mut device.tdma, half.view_mut());
            // SAFETY: every chip receives all halves; `Cap` tiles are disjoint.
            let view = unsafe {
                dst.view_mut().reshape::<
                    EveryChip<SrcChips>,
                    m![Cap, { Full<SrcChips, Cluster, Slice, Elem, Inner> }],
                >()
            }
            .tile::<m![Cap], 1, m![
                Cap = 1 #{!} Cap,
                { Full<SrcChips, Cluster, Slice, Elem, Inner> }
            ]>(tile);
            half.view().to_hbm_view(&mut device.pdma, view);
        }
        dst
    }
}

impl<'a, D, SrcChips, Cluster, Slice, Elem, DstChips, HbmElem>
    Module<(&'a DmTensor<D, SrcChips, Cluster, Slice, Elem>, usize)>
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
        (input, prefix): (&'a DmTensor<D, SrcChips, Cluster, Slice, Elem>, usize),
    ) -> Self::Output {
        let mut dst = HbmTensor::new();
        dm_gather_prefix(device, &mut dst, input, prefix);
        dst
    }
}

impl<'a, D, SrcChips, Cluster, Slice, Elem, DstChips, HbmElem>
    Module<(
        HbmTensor<D, DstChips, HbmElem>,
        &'a DmTensor<D, SrcChips, Cluster, Slice, Elem>,
        usize,
    )> for Transfer<HbmTensor<D, DstChips, HbmElem>, AllGather<Tdma>>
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
        (mut dst, input, prefix): (
            HbmTensor<D, DstChips, HbmElem>,
            &'a DmTensor<D, SrcChips, Cluster, Slice, Elem>,
            usize,
        ),
    ) -> Self::Output {
        dm_gather_prefix(device, &mut dst, input, prefix);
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

impl<'a, D, SrcChips, SrcElem, DstChips, HbmElem, E>
    Module<(&'a HbmTensor<D, SrcChips, SrcElem>, usize)>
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
        (input, prefix): (&'a HbmTensor<D, SrcChips, SrcElem>, usize),
    ) -> Self::Output {
        let mut dst = HbmTensor::new();
        all_gather_hbm::<E, _, _, _, _, _>(device, &mut dst, input, prefix);
        dst
    }
}

impl<'a, D, SrcChips, SrcElem, DstChips, HbmElem, E>
    Module<(
        HbmTensor<D, DstChips, HbmElem>,
        &'a HbmTensor<D, SrcChips, SrcElem>,
        usize,
    )> for Transfer<HbmTensor<D, DstChips, HbmElem>, AllGather<E>>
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
        (mut dst, input, prefix): (
            HbmTensor<D, DstChips, HbmElem>,
            &'a HbmTensor<D, SrcChips, SrcElem>,
            usize,
        ),
    ) -> Self::Output {
        all_gather_hbm::<E, _, _, _, _, _>(device, &mut dst, input, prefix);
        dst
    }
}

impl<'a, D, X, R, T, DX, DE, E, const OFF: usize, const LEN: usize>
    Module<(
        HbmTensor<D, DX, DE>,
        &'a HbmTensor<D, X, Pair<R, T>>,
        SlicePrefix<OFF, LEN>,
        usize,
    )> for Transfer<HbmTensor<D, DX, DE>, AllGather<E>>
where
    D: MaterializableScalar,
    X: M + 'static,
    R: M + 'static,
    T: M + 'static,
    DX: M,
    DE: M,
    E: HbmDma,
    AllGather<E>: TransferMethod,
{
    type Output = HbmTensor<D, DX, DE>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, src, _, prefix): (
            HbmTensor<D, DX, DE>,
            &'a HbmTensor<D, X, Pair<R, T>>,
            SlicePrefix<OFF, LEN>,
            usize,
        ),
    ) -> Self::Output {
        slice_gather::<E, _, _, _, _, _, _, OFF, LEN>(device, &mut dst, src, prefix);
        dst
    }
}

impl<'a, D, X, R, T, DX, DE, E, const LEN: usize>
    Module<(
        HbmTensor<D, DX, DE>,
        &'a HbmTensor<D, X, Pair<R, T>>,
        TileWindow<LEN>,
    )> for Transfer<HbmTensor<D, DX, DE>, AllGather<E>>
where
    D: MaterializableScalar,
    X: M + 'static,
    R: M + 'static,
    T: M + 'static,
    DX: M,
    DE: M,
    E: HbmDma,
    AllGather<E>: TransferMethod,
{
    type Output = HbmTensor<D, DX, DE>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, src, TileWindow(offset)): (
            HbmTensor<D, DX, DE>,
            &'a HbmTensor<D, X, Pair<R, T>>,
            TileWindow<LEN>,
        ),
    ) -> Self::Output {
        window_gather::<E, _, _, _, _, _, _, LEN>(device, &mut dst, src, offset);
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

impl<'a, D, Chips, PeerAxisOut, PanelAxis, Rest, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<PanelAxis, Rest>>>,
        usize,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<PanelAxis, Rest>>>, AllToAll<Tdma>>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    PeerAxisOut: M + 'static,
    PanelAxis: M + 'static,
    Rest: M + 'static,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<PanelAxis, Rest>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, panel, src): (
            HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<PanelAxis, Rest>>>,
            usize,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        type PeerSym<X> = Symbol<PeerAxis<X>>;
        const {
            assert!(
                matches!(Chips::SIZE, 2 | 4 | 8)
                    && PeerAxisOut::SIZE == Chips::SIZE
                    && Cluster::SIZE == Chips::SIZE
                    && PanelAxis::SIZE > 0,
                "DM->HBM panel AllToAll requires matching chip/cluster/peer counts"
            );
        }
        let panel = panel % PanelAxis::SIZE;
        // SAFETY: Cluster::SIZE == Chips::SIZE; relabels destination chip axis to PeerSym<Chips>
        // so each cluster c on chip x writes directly into chip c's slot x at panel.
        let src_view = unsafe { src.view().reshape::<Chips, PeerSym<Chips>, Slice, Elem>() };
        let dst_view = unsafe {
            dst.view_mut()
                .reshape::<PeerSym<Chips>, m![{ Chips }, { PanelAxis }, { Rest }]>()
        }
        .tile::<
            PanelAxis,
            1,
            m![{ Chips }, { PanelAxis } = 1 #{!} ({ Symbol<SizeOf<PanelAxis>> }), { Rest }],
        >(panel);
        src_view.to_hbm_view(&mut device.tdma, dst_view);
        dst
    }
}

impl<'a, D, Chips, PeerAxisOut, Rest, Cluster, Slice, Elem>
    Module<(ChipShard<()>, &'a DmTensor<D, Chips, Cluster, Slice, Elem>)>
    for Transfer<HbmTensor<D, Chips, Pair<PeerAxisOut, Rest>>, AllGather<Tdma>>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    PeerAxisOut: M + 'static,
    Rest: M + 'static,
    Cluster: M + 'static,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<PeerAxisOut, Rest>>;

    fn forward(
        &self,
        device: &mut Device,
        (ChipShard(()), src): (ChipShard<()>, &'a DmTensor<D, Chips, Cluster, Slice, Elem>),
    ) -> Self::Output {
        const {
            assert!(
                Chips::SIZE == 2 && PeerAxisOut::SIZE == 2 && Cluster::SIZE == 2,
                "ChipShard peer AllGather requires 2 chips and 2 clusters"
            );
        }
        let mut dst = Self::Output::new();
        let mut send: DmTensor<D, Chips, m![1 # 2], Slice, Elem> = DmTensor::new();
        src.view()
            .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(0)
            .cluster_tile::<Cluster, 1, Padding<Identity, Symbol<SizeOf<Cluster>>>>(1)
            .to_dm_view(
                &mut device.tdma,
                send.view_mut()
                    .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>>(0),
            );
        src.view()
            .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(1)
            .cluster_tile::<Cluster, 1, Padding<Identity, Symbol<SizeOf<Cluster>>>>(0)
            .to_dm_view(
                &mut device.tdma,
                send.view_mut()
                    .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>>(1),
            );
        // SAFETY: `Broadcast<2>` writes sender chip's peer half into `PeerAxisOut = sender` with zero pre-barrier.
        let every = unsafe {
            dst.view_mut()
                .reshape::<Broadcast<2>, m![{ Chips }, { Rest }]>()
        };
        send.view().to_hbm_view(&mut device.tdma, every);
        dst
    }
}

impl<'a, D, Chips, PeerAxisOut, Outer, Rest, Cluster, Slice, Elem>
    Module<(
        HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<Outer, Rest>>>,
        ChipShard<usize>,
        &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
    )> for Transfer<HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<Outer, Rest>>>, AllGather<Tdma>>
where
    D: MaterializableScalar,
    Chips: M + 'static,
    PeerAxisOut: M + 'static,
    Outer: M + 'static,
    Rest: M + 'static,
    Cluster: M + 'static,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<Outer, Rest>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, ChipShard(outer_idx), src): (
            HbmTensor<D, Chips, Pair<PeerAxisOut, Pair<Outer, Rest>>>,
            ChipShard<usize>,
            &'a DmTensor<D, Chips, Cluster, Slice, Elem>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Chips::SIZE == 2 && PeerAxisOut::SIZE == 2 && Cluster::SIZE == 2 && Outer::SIZE > 0,
                "tiled ChipShard peer AllGather requires 2 chips, 2 clusters, and Outer > 0"
            );
        }
        let outer = outer_idx % Outer::SIZE;
        let mut send: DmTensor<D, Chips, m![1 # 2], Slice, Elem> = DmTensor::new();
        src.view()
            .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(0)
            .cluster_tile::<Cluster, 1, Padding<Identity, Symbol<SizeOf<Cluster>>>>(1)
            .to_dm_view(
                &mut device.tdma,
                send.view_mut()
                    .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>>(0),
            );
        src.view()
            .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>>>(1)
            .cluster_tile::<Cluster, 1, Padding<Identity, Symbol<SizeOf<Cluster>>>>(0)
            .to_dm_view(
                &mut device.tdma,
                send.view_mut()
                    .chip_tile::<Chips, 1, Padding<Identity, Symbol<SizeOf<Chips>>, { PaddingKind::Bottom }>>(1),
            );
        // SAFETY: `Broadcast<2>` writes sender chip's peer half into `PeerAxisOut = sender` with zero pre-barrier.
        let every = unsafe {
            dst.view_mut()
                .reshape::<Broadcast<2>, m![{ Chips }, { Outer }, { Rest }]>()
        }
        .tile::<Outer, 1, m![{ Chips }, { Outer } = 1 #{!} ({ Symbol<SizeOf<Outer>> }), { Rest }]>(
            outer,
        );
        send.view().to_hbm_view(&mut device.tdma, every);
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

impl<'a, D, X, DX, Head, Pass, Rest, SrcElem, E, const OFF: usize>
    Module<(
        HbmTensor<D, DX, Pair<Head, Pair<Symbol<Pass>, Rest>>>,
        &'a HbmTensor<D, X, SrcElem>,
        SlicePrefix<OFF, 1>,
    )> for Transfer<HbmTensor<D, DX, Pair<Head, Pair<Symbol<Pass>, Rest>>>, AllToAll<E>>
where
    D: MaterializableScalar,
    X: M + 'static,
    DX: M,
    Head: M + 'static,
    Pass: AxisName,
    Rest: M + 'static,
    SrcElem: M,
    E: HbmDma,
    AllToAll<E>: TransferMethod,
{
    type Output = HbmTensor<D, DX, Pair<Head, Pair<Symbol<Pass>, Rest>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, src, _): (
            HbmTensor<D, DX, Pair<Head, Pair<Symbol<Pass>, Rest>>>,
            &'a HbmTensor<D, X, SrcElem>,
            SlicePrefix<OFF, 1>,
        ),
    ) -> Self::Output {
        type PeerSym<X> = Symbol<PeerAxis<X>>;
        const {
            assert!(
                matches!(X::SIZE, 2 | 4 | 8) && DX::SIZE == X::SIZE,
                "AllToAll requires 2, 4, or 8 chips with matching destination width"
            );
            assert!(
                Head::SIZE == X::SIZE && SrcElem::SIZE == Head::SIZE * Pass::SIZE * Rest::SIZE,
                "AllToAll slice requires matching peer partition and volume"
            );
            assert!(OFF < Pass::SIZE, "AllToAll slice offset out of range");
        }
        // SAFETY: X::SIZE == Head::SIZE and SrcElem::SIZE == Head * Pass * Rest.
        let src_p = unsafe {
            src.view()
                .reshape::<X, m![{ PeerSym<X> }, Pass, { Rest }]>()
        }
        .tile::<m![Pass], 1, m![{ PeerSym<X> }, Pass = 1 # Pass, { Rest }]>(OFF);
        // SAFETY: DX::SIZE == X::SIZE and destination holds [Head, Pass, Rest].
        let dst_p = unsafe {
            dst.view_mut()
                .reshape::<PeerSym<X>, m![{ X }, Pass, { Rest }]>()
        }
        .tile::<m![Pass], 1, m![{ X }, Pass = 1 #{!} Pass, { Rest }]>(OFF);
        E::copy(device, src_p, dst_p);
        dst
    }
}

impl<'a, D, X, DX, Head, R, T, SrcElem, E, const OFF: usize, const LEN: usize>
    Module<(
        HbmTensor<D, DX, Pair<Head, Pair<R, T>>>,
        &'a HbmTensor<D, X, SrcElem>,
        SlicePrefix<OFF, LEN>,
        usize,
    )> for Transfer<HbmTensor<D, DX, Pair<Head, Pair<R, T>>>, AllToAll<E>>
where
    D: MaterializableScalar,
    X: M + 'static,
    DX: M,
    Head: M + 'static,
    R: M + 'static,
    T: M + 'static,
    SrcElem: M,
    E: HbmDma,
    AllToAll<E>: TransferMethod,
{
    type Output = HbmTensor<D, DX, Pair<Head, Pair<R, T>>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, src, _, prefix): (
            HbmTensor<D, DX, Pair<Head, Pair<R, T>>>,
            &'a HbmTensor<D, X, SrcElem>,
            SlicePrefix<OFF, LEN>,
            usize,
        ),
    ) -> Self::Output {
        type PeerSym<X> = Symbol<PeerAxis<X>>;
        type RowTop<R> = Padding<Resize<R, Broadcast<1>>, Symbol<SizeOf<R>>, { PaddingKind::Top }>;
        type RowBot<R> =
            Padding<Resize<R, Broadcast<1>>, Symbol<SizeOf<R>>, { PaddingKind::Bottom }>;
        type WinTop<R, const LEN: usize> =
            Padding<Resize<R, Broadcast<LEN>>, Symbol<SizeOf<R>>, { PaddingKind::Top }>;
        type WinBot<R, const LEN: usize> =
            Padding<Resize<R, Broadcast<LEN>>, Symbol<SizeOf<R>>, { PaddingKind::Bottom }>;
        const {
            assert!(
                matches!(X::SIZE, 2 | 4 | 8) && DX::SIZE == X::SIZE,
                "AllToAll requires 2, 4, or 8 chips with matching destination width"
            );
            assert!(
                Head::SIZE == X::SIZE && SrcElem::SIZE == Head::SIZE * R::SIZE * T::SIZE,
                "AllToAll slice requires matching peer partition and volume"
            );
            assert!(
                LEN > 0 && OFF + LEN <= R::SIZE,
                "AllToAll slice exceeds row capacity"
            );
        }
        // ponytail: pinned std lacks HbmTensorView::to_hbm_prefix; use it directly after std pin bump.
        if prefix >= LEN {
            // SAFETY: X::SIZE == Head::SIZE and SrcElem::SIZE == Head * R * T.
            let src_w = unsafe { src.view().reshape::<X, m![{ PeerSym<X> }, { R }, { T }]>() }
                .tile::<R, LEN, m![{ PeerSym<X> }, { WinTop<R, LEN> }, { T }]>(OFF);
            // SAFETY: DX::SIZE == X::SIZE and destination holds [Head, R, T].
            let dst_w = unsafe {
                dst.view_mut()
                    .reshape::<PeerSym<X>, m![{ X }, { R }, { T }]>()
            }
            .tile::<R, LEN, m![{ X }, { WinBot<R, LEN> }, { T }]>(OFF);
            E::copy(device, src_w, dst_w);
        } else {
            for row in 0..prefix {
                // SAFETY: X::SIZE == Head::SIZE and SrcElem::SIZE == Head * R * T.
                let src_r = unsafe { src.view().reshape::<X, m![{ PeerSym<X> }, { R }, { T }]>() }
                    .tile::<R, 1, m![{ PeerSym<X> }, { RowTop<R> }, { T }]>(OFF + row);
                // SAFETY: DX::SIZE == X::SIZE and destination holds [Head, R, T].
                let dst_r = unsafe {
                    dst.view_mut()
                        .reshape::<PeerSym<X>, m![{ X }, { R }, { T }]>()
                }
                .tile::<R, 1, m![{ X }, { RowBot<R> }, { T }]>(OFF + row);
                E::copy(device, src_r, dst_r);
            }
        }
        dst
    }
}

impl<D, Chips, SrcElem, DstElem, E> Module<&HbmTensor<D, Chips, SrcElem>>
    for Transfer<HbmTensor<D, Chips, DstElem>, ReduceScatter<E>>
where
    D: Float,
    Chips: M + 'static,
    SrcElem: M,
    DstElem: M + 'static,
    E: HbmDma,
    ReduceScatter<E>: TransferMethod,
{
    type Output = HbmTensor<D, Chips, DstElem>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, SrcElem>) -> Self::Output {
        const {
            assert!(Chips::SIZE >= 2, "ReduceScatter requires at least 2 chips");
            assert!(
                DstElem::SIZE > 0 && DstElem::SIZE.is_multiple_of(8),
                "ReduceScatter shard element count must be a positive multiple of 8"
            );
            assert!(
                SrcElem::SIZE == Chips::SIZE * DstElem::SIZE,
                "ReduceScatter input volume must equal Chips * shard volume"
            );
        }
        type Own<X> = m![{ Symbol<Owner<X>> }];
        type ShardF<F> = m![{ Symbol<Flat<F>> }];
        type Cl<F> = m![{ Symbol<Flat<F>> } / ({ Symbol<RsClStride<F>> }) # 2];
        type Sl<F> =
            m![{ Symbol<Flat<F>> } % ({ Symbol<RsClStride<F>> }) / ({ Symbol<RsEl<F>> }) # 256];
        type El<F> = m![{ Symbol<Flat<F>> } % ({ Symbol<RsEl<F>> })];

        // SAFETY: SrcElem::SIZE == Chips::SIZE * DstElem::SIZE; splits into N contiguous shards.
        let parts = unsafe {
            input
                .view()
                .reshape::<Chips, m![{ Own<Chips> }, { ShardF<DstElem> }]>()
        };
        let mut gathered: HbmTensor<D, Own<Chips>, m![{ Chips }, { ShardF<DstElem> }]> =
            HbmTensor::new();
        E::copy(device, parts, gathered.view_mut());

        let load_shard =
            |device: &mut Device,
             idx: usize|
             -> DmTensor<D, Own<Chips>, Cl<DstElem>, Sl<DstElem>, El<DstElem>> {
                gathered
                    .view()
                    .tile::<
                        Chips,
                        1,
                        m![{ Chips } = 1 # ({ Symbol<SizeOf<Chips>> }), { ShardF<DstElem> }],
                    >(idx)
                    .to_dm(&mut device.tdma)
            };

        let out_dm: DmTensor<D, Own<Chips>, Cl<DstElem>, Sl<DstElem>, El<DstElem>> =
            if const { Chips::SIZE == 2 } {
                let s0 = load_shard(device, 0);
                let s1 = load_shard(device, 1);
                sum_dm_pair::<D, D, _, _, _, _>(device, &s0, &s1)
            } else if const { Chips::SIZE == 4 } {
                let s0 = load_shard(device, 0);
                let s1 = load_shard(device, 1);
                let acc01 = sum_dm_pair::<D, f32, _, _, _, _>(device, &s0, &s1);
                let s2 = load_shard(device, 2);
                let s3 = load_shard(device, 3);
                let acc23 = sum_dm_pair::<D, f32, _, _, _, _>(device, &s2, &s3);
                sum_dm_pair::<f32, D, _, _, _, _>(device, &acc01, &acc23)
            } else {
                let s0 = load_shard(device, 0);
                let s1 = load_shard(device, 1);
                let mut acc = sum_dm_pair::<D, f32, _, _, _, _>(device, &s0, &s1);
                #[unroll]
                for idx in 2..const { Chips::SIZE - 1 } {
                    let s = load_shard(device, idx);
                    let sf = cast_dm_f32(device, &s);
                    acc = sum_dm_pair::<f32, f32, _, _, _, _>(device, &acc, &sf);
                }
                let last = load_shard(device, const { Chips::SIZE - 1 });
                let last_f = cast_dm_f32(device, &last);
                sum_dm_pair::<f32, D, _, _, _, _>(device, &acc, &last_f)
            };

        let mut dst_owner: HbmTensor<D, Own<Chips>, ShardF<DstElem>> = HbmTensor::new();
        out_dm
            .view()
            .to_hbm_view(&mut device.tdma, dst_owner.view_mut());
        // SAFETY: Owner::SIZE == Chips::SIZE and Flat<DstElem>::SIZE == DstElem::SIZE.
        unsafe { dst_owner.reshape() }
    }
}

impl<'a, P, D, Chips, Cluster, Slice, SrcElem, DstElem>
    Module<&'a DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Peer<P, DmTensor<D, Chips, Cluster, Slice, DstElem>, Tdma>
where
    P: ChipPermutation,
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
        input: &'a DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        const {
            assert!(
                Chips::SIZE == P::CHIPS,
                "Peer chip count must match static permutation"
            );
            assert!(
                valid_permutation(P::ORDER, P::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
        }
        check_dm_bounds::<Cluster, Slice>();
        P::dm_shuffle(input, &mut device.tdma)
    }
}

impl<'a, P, D, Chips, Elem> Module<&'a HbmTensor<D, Chips, Elem>>
    for Peer<P, HbmTensor<D, Chips, Elem>, Pdma>
where
    P: ChipPermutation,
    D: MaterializableScalar,
    Chips: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Elem>;

    fn forward(&self, device: &mut Device, input: &'a HbmTensor<D, Chips, Elem>) -> Self::Output {
        const {
            assert!(
                Chips::SIZE == P::CHIPS,
                "Peer Pdma chip count must match static permutation"
            );
            assert!(
                valid_permutation(P::ORDER, P::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
        }
        P::hbm_shuffle(input, &mut device.pdma)
    }
}

impl<'a, P, D, Chips, Cluster, Slice, SrcElem, DstElem>
    Module<&'a DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Peer<P, DmTensor<D, Chips, Cluster, Slice, DstElem>, ChipSlice>
where
    P: ChipPermutation,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        type AxisToSlice<S, Dst> = m![{ S } / ({ Symbol<SizeOf<Dst>> })];
        const {
            assert!(
                Chips::SIZE == P::CHIPS && Chips::SIZE <= MAX_SLICE_CHIPS,
                "Peer ChipSlice chip count must match static permutation"
            );
            assert!(
                valid_permutation(P::ORDER, P::CHIPS),
                "Peer permutation must be a valid bijection over 0..CHIPS"
            );
            assert!(
                DstElem::SIZE > 0
                    && SrcElem::SIZE.is_multiple_of(DstElem::SIZE)
                    && SrcElem::SIZE / DstElem::SIZE >= 2
                    && Chips::SIZE.is_multiple_of(SrcElem::SIZE / DstElem::SIZE),
                "Peer ChipSlice requires outer slice axis >= 2 dividing chip count"
            );
        }
        check_dm_bounds::<Cluster, Slice>();
        P::dm_shuffle_slice::<
            D,
            Chips,
            Cluster,
            Slice,
            SrcElem,
            AxisToSlice<SrcElem, DstElem>,
            DstElem,
        >(input, &mut device.tdma)
    }
}

impl<'a, D, Chips, Cluster, Slice, SrcElem, DstElem>
    Module<&'a DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Transfer<DmTensor<D, Chips, Cluster, Slice, DstElem>, ChipSlice>
where
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'a DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    ) -> Self::Output {
        type AxisToSlice<S, Dst> = m![{ S } / ({ Symbol<SizeOf<Dst>> })];
        const {
            assert!(
                matches!(Chips::SIZE, 2 | 4 | 8),
                "ChipSlice requires 2, 4, or 8 chips"
            );
            assert!(
                DstElem::SIZE > 0
                    && SrcElem::SIZE.is_multiple_of(DstElem::SIZE)
                    && SrcElem::SIZE / DstElem::SIZE >= 2
                    && Chips::SIZE.is_multiple_of(SrcElem::SIZE / DstElem::SIZE),
                "ChipSlice requires outer slice axis >= 2 dividing chip count"
            );
        }
        check_dm_bounds::<Cluster, Slice>();
        match const { Chips::SIZE } {
            2 => chip_slice::<2, _, _, _, _, _, AxisToSlice<SrcElem, DstElem>, _>(
                input,
                &mut device.tdma,
            ),
            4 => chip_slice::<4, _, _, _, _, _, AxisToSlice<SrcElem, DstElem>, _>(
                input,
                &mut device.tdma,
            ),
            _ => chip_slice::<8, _, _, _, _, _, AxisToSlice<SrcElem, DstElem>, _>(
                input,
                &mut device.tdma,
            ),
        }
    }
}

struct JoinAxis<X, C, S, E, H>(AxisMarker<X, C, S, E, H>);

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

struct JoinHalf<X, C, S, E, H>(AxisMarker<X, C, S, E, H>);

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

struct JoinInner<X, C, S, E, H>(AxisMarker<X, C, S, E, H>);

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

struct JoinTail<X, C, S, E, H>(AxisMarker<X, C, S, E, H>);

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

struct GatherFullRows<X, C, S, E, I>(AxisMarker<X, C, S, E, I>);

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

#[derive(Clone, Debug)]
struct Owner<Chips>(PhantomData<Chips>);

impl<Chips: M + 'static> AxisName for Owner<Chips> {
    const NAME: Ident = Ident::new("Owner");
    const SIZE: usize = Chips::SIZE;
}

#[derive(Clone, Debug)]
struct PeerAxis<Chips>(PhantomData<fn() -> Chips>);

impl<Chips: M + 'static> AxisName for PeerAxis<Chips> {
    const NAME: Ident = Ident::new("PeerChip");
    const SIZE: usize = Chips::SIZE;
}

#[derive(Clone, Debug)]
struct RsClStride<F>(PhantomData<F>);

impl<F: M + 'static> AxisName for RsClStride<F> {
    const NAME: Ident = Ident::new("RsClStride");
    const SIZE: usize = RsSl::<F>::SIZE * RsEl::<F>::SIZE;
}

#[derive(Clone, Debug)]
struct RsCl<F>(PhantomData<F>);

impl<F: M + 'static> AxisName for RsCl<F> {
    const NAME: Ident = Ident::new("RsCl");
    const SIZE: usize = {
        let sl = max_pow2_div(F::SIZE / 8, 256);
        if (F::SIZE / (8 * sl)).is_multiple_of(2) && F::SIZE >= 4096 {
            2
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
struct RsSl<F>(PhantomData<F>);

impl<F: M + 'static> AxisName for RsSl<F> {
    const NAME: Ident = Ident::new("RsSl");
    const SIZE: usize = max_pow2_div(F::SIZE / 8, 256);
}

#[derive(Clone, Debug)]
struct RsEl<F>(PhantomData<F>);

impl<F: M + 'static> AxisName for RsEl<F> {
    const NAME: Ident = Ident::new("RsEl");
    const SIZE: usize = F::SIZE / (RsCl::<F>::SIZE * RsSl::<F>::SIZE);
}

struct PrefixAxis<X, H>(PairMarker<X, H>);

impl<X, H> Clone for PrefixAxis<X, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<X, H> core::fmt::Debug for PrefixAxis<X, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PrefixAxis")
    }
}

impl<X: ConstMapping + 'static, H: ConstMapping + 'static> AxisName for PrefixAxis<X, H> {
    const NAME: Ident = resolve_prefix::<X, H>().0;
    const SIZE: usize = resolve_prefix::<X, H>().1;
}

struct PrefixTail<X, E, H>(TriMarker<X, E, H>);

impl<X, E, H> Clone for PrefixTail<X, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<X, E, H> core::fmt::Debug for PrefixTail<X, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PrefixTail")
    }
}

impl<X: ConstMapping + 'static, E: ConstMapping + 'static, H: ConstMapping + 'static> AxisName
    for PrefixTail<X, E, H>
{
    const NAME: Ident = Ident::new("PrefixTail");
    const SIZE: usize = {
        let rows = PrefixAxis::<X, H>::SIZE;
        if rows > 0 && E::SIZE.is_multiple_of(rows) {
            E::SIZE / rows
        } else {
            1
        }
    };
}

struct PrefixAfter<X, E, H>(TriMarker<X, E, H>);

impl<X, E, H> Clone for PrefixAfter<X, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<X, E, H> core::fmt::Debug for PrefixAfter<X, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PrefixAfter")
    }
}

impl<X: ConstMapping + 'static, E: ConstMapping + 'static, H: ConstMapping + 'static> AxisName
    for PrefixAfter<X, E, H>
{
    const NAME: Ident = Ident::new("PrefixAfter");
    const SIZE: usize = if H::MAP.contains_map(X::MAP) {
        H::MAP.trailing_disjoint_size(X::MAP)
    } else {
        JoinHalf::<X, Broadcast<1>, Broadcast<1>, E, H>::SIZE
            * JoinInner::<X, Broadcast<1>, Broadcast<1>, E, H>::SIZE
    };
}

struct PrefixBefore<X, E, H>(TriMarker<X, E, H>);

impl<X, E, H> Clone for PrefixBefore<X, E, H> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<X, E, H> core::fmt::Debug for PrefixBefore<X, E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PrefixBefore")
    }
}

impl<X: ConstMapping + 'static, E: ConstMapping + 'static, H: ConstMapping + 'static> AxisName
    for PrefixBefore<X, E, H>
{
    const NAME: Ident = Ident::new("PrefixBefore");
    const SIZE: usize = {
        let denom = PrefixAxis::<X, H>::SIZE * PrefixAfter::<X, E, H>::SIZE;
        if denom > 0 && E::SIZE.is_multiple_of(denom) {
            E::SIZE / denom
        } else {
            1
        }
    };
}

/// Validates that `order` is a bijection over `0..chips`.
pub const fn valid_permutation(order: &[usize], chips: usize) -> bool {
    if order.len() != chips || chips == 0 {
        return false;
    }
    let mut dst = 0;
    while dst < chips {
        let src = order[dst];
        if src >= chips {
            return false;
        }
        let mut prev = 0;
        while prev < dst {
            if order[prev] == src {
                return false;
            }
            prev += 1;
        }
        dst += 1;
    }
    true
}

const fn slice_indices<const N: usize>(axis: usize) -> [usize; N] {
    let mut out = [0; N];
    let mut c = 0;
    while c < N {
        out[c] = c % axis;
        c += 1;
    }
    out
}

fn shuffle_slice<
    const N: usize,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    AxisToSlice: M,
    DstElem: M,
>(
    input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    dma: &mut DmaContext<{ Dma::Tensor }>,
    order: [usize; N],
) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
    let idx: [usize; N] = const { slice_indices::<N>(AxisToSlice::SIZE) };
    input
        .view()
        .chip_shuffle(order)
        .chip_slice::<AxisToSlice, DstElem>(idx)
        .to_dm(dma)
}

fn chip_slice<
    const N: usize,
    D: MaterializableScalar,
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    AxisToSlice: M,
    DstElem: M,
>(
    input: &DmTensor<D, Chips, Cluster, Slice, SrcElem>,
    dma: &mut DmaContext<{ Dma::Tensor }>,
) -> DmTensor<D, Chips, Cluster, Slice, DstElem> {
    let idx: [usize; N] = const { slice_indices::<N>(AxisToSlice::SIZE) };
    input
        .view()
        .chip_slice::<AxisToSlice, DstElem>(idx)
        .to_dm(dma)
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

fn gather_tile_n<D, SrcChips, DstChips, Cap, Inner, Cluster, Slice, Elem>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
    tile: usize,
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

    // SAFETY: Cap divides by gathered tile rows; EveryChip<SrcChips> emits N-chip tiled AllGather.
    let view = unsafe {
        dst.view_mut()
            .reshape::<EveryChip<SrcChips>, GatheredShape<Cap, SrcChips, Cluster, Slice, Elem, Inner>>()
    }
    .tile::<
        m![Cap / ({ FullRows<SrcChips, Cluster, Slice, Elem, Inner> })],
        1,
        GatheredTile<Cap, SrcChips, Cluster, Slice, Elem, Inner>,
    >(tile);
    src.view().to_hbm_view(&mut device.tdma, view);
}

fn gather_tile_split_outer_n<
    const N: usize,
    D,
    SrcChips,
    DstChips,
    Cap,
    Inner,
    Cluster,
    Slice,
    Elem,
>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
    tile: usize,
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
    type SplitJoined<X, C, S, E, H> = m![
        { X },
        ({ Symbol<OuterAxis<X, C, S, E, H>> })
            % ({ Symbol<OuterHalf<X, C, S, E, H>> })
            / ({ Symbol<OuterChunk<X, C, S, E, H>> }),
        { H } % ({ Symbol<OuterRest<X, C, S, E, H>> })
    ];
    // SAFETY: Cap tiles disjoint slots while Broadcast<N> writes contiguous split-outer halves.
    let view = unsafe {
        dst.view_mut().reshape::<
            Broadcast<N>,
            m![Cap, { SplitJoined<SrcChips, Cluster, Slice, Elem, Inner> }],
        >()
    }
    .tile::<
        m![Cap],
        1,
        m![Cap = 1 #{!} Cap, { SplitJoined<SrcChips, Cluster, Slice, Elem, Inner> }],
    >(tile);
    src.view().to_hbm_view(&mut device.tdma, view);
}

fn gather_tile_inner_n<const N: usize, D, SrcChips, DstChips, Cap, Inner, Cluster, Slice, Elem>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DstChips, Pair<Symbol<Cap>, Inner>>,
    tile: usize,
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
    type Joined<X, C, S, E, H> = m![
        { H } / ({ Symbol<JoinTail<X, C, S, E, H>> }),
        { X },
        ({ Symbol<JoinAxis<X, C, S, E, H>> }) % ({ Symbol<JoinHalf<X, C, S, E, H>> }),
        { H } % ({ Symbol<JoinInner<X, C, S, E, H>> })
    ];
    // SAFETY: SrcChips::SIZE == DstChips::SIZE == N; Cap tiles disjoint slots while Broadcast<N>
    // gathers each chip's feature half into Joined<Inner>.
    let view = unsafe {
        dst.view_mut()
            .reshape::<Broadcast<N>, m![Cap, { Joined<SrcChips, Cluster, Slice, Elem, Inner> }]>()
    }
    .tile::<m![Cap], 1, m![Cap = 1 #{!} Cap, { Joined<SrcChips, Cluster, Slice, Elem, Inner> }]>(
        tile,
    );
    src.view().to_hbm_view(&mut device.tdma, view);
}

fn gather_tile<D, SrcChips, DstChips, Cap, Inner, Cluster, Slice, Elem>(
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
    const {
        assert!(
            SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
            "tiled AllGather requires >= 2 chips with matching destination chip count"
        );
    }
    if const { is_split_outer_join::<SrcChips, Cluster, Slice, Elem, Inner>() } {
        let tile = index % Cap::SIZE;
        match const { SrcChips::SIZE } {
            2 => gather_tile_split_outer_n::<2, _, _, _, _, _, _, _, _>(device, dst, tile, src),
            4 => gather_tile_split_outer_n::<4, _, _, _, _, _, _, _, _>(device, dst, tile, src),
            8 => gather_tile_split_outer_n::<8, _, _, _, _, _, _, _, _>(device, dst, tile, src),
            _ => panic!("AllGather supports 2, 4, or 8 chips"),
        }
        return;
    }
    if const {
        Elem::MAP
            .concat(Slice::MAP)
            .concat(Cluster::MAP)
            .join_axis(Inner::MAP, SrcChips::SIZE)
            .is_some()
    } {
        const {
            let tail = JoinTail::<SrcChips, Cluster, Slice, Elem, Inner>::SIZE;
            assert!(
                Cap::SIZE > 0
                    && tail > 0
                    && Inner::SIZE.is_multiple_of(tail)
                    && JoinHalf::<SrcChips, Cluster, Slice, Elem, Inner>::SIZE > 0,
                "tiled feature AllGather must preserve HBM element volume"
            );
        }
        let tile = index % Cap::SIZE;
        match const { SrcChips::SIZE } {
            2 => gather_tile_inner_n::<2, _, _, _, _, _, _, _, _>(device, dst, tile, src),
            4 => gather_tile_inner_n::<4, _, _, _, _, _, _, _, _>(device, dst, tile, src),
            8 => gather_tile_inner_n::<8, _, _, _, _, _, _, _, _>(device, dst, tile, src),
            _ => panic!("AllGather supports 2, 4, or 8 chips"),
        }
        return;
    }
    const {
        let full = GatherFullRows::<SrcChips, Cluster, Slice, Elem, Inner>::SIZE;
        assert!(
            full > 0 && Cap::SIZE.is_multiple_of(full),
            "tiled AllGather HBM capacity must divide by gathered tile rows"
        );
    }
    let tile =
        index % const { Cap::SIZE / GatherFullRows::<SrcChips, Cluster, Slice, Elem, Inner>::SIZE };
    gather_tile_n::<_, _, _, _, _, _, _, _>(device, dst, tile, src)
}

const fn resolve_prefix<SrcChips: ConstMapping, HbmElem: ConstMapping>() -> (Ident, usize) {
    match HbmElem::MAP.disjoint_axis(SrcChips::MAP) {
        Some((ident, full, _)) => (ident, full),
        None => (Ident::new("Prefix"), 1),
    }
}

fn gather_prefix<Row, D, SrcChips, Cluster, Slice, Elem, DstChips, DstElem, ViewElem>(
    device: &mut Device,
    input: &DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    dst: &mut HbmTensor<D, DstChips, DstElem>,
    prefix: usize,
) where
    Row: M,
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
    input
        .view()
        .to_hbm_prefix::<Row, _, _, _>(&mut device.tdma, view, prefix);
}

fn dm_gather_prefix<D, SrcChips, Cluster, Slice, Elem, DstChips, HbmElem>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DstChips, HbmElem>,
    input: &DmTensor<D, SrcChips, Cluster, Slice, Elem>,
    prefix: usize,
) where
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    Cluster: ConstMapping + 'static,
    Slice: ConstMapping + 'static,
    Elem: ConstMapping + 'static,
    DstChips: ConstMapping,
    HbmElem: ConstMapping + 'static,
{
    const {
        assert!(
            SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
            "AllGather chip count must match destination width"
        );
        assert!(
            HbmElem::MAP.disjoint_axis(SrcChips::MAP).is_some(),
            "AllGather prefix requires a named non-chip leading axis"
        );
    }
    type Row<X, H> = Symbol<PrefixAxis<X, H>>;
    if const { HbmElem::MAP.contains_map(SrcChips::MAP) } {
        gather_prefix::<Row<SrcChips, HbmElem>, _, _, _, _, _, _, _, HbmElem>(
            device, input, dst, prefix,
        );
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
        gather_prefix::<
            Row<SrcChips, HbmElem>,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            Joined<SrcChips, Cluster, Slice, Elem, HbmElem>,
        >(device, input, dst, prefix);
    }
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

fn hbm_gather_rows<E, D, SrcChips, SrcElem, DstChips, HbmElem>(
    device: &mut Device,
    input: &HbmTensor<D, SrcChips, SrcElem>,
    dst: &mut HbmTensor<D, DstChips, HbmElem>,
    prefix: usize,
) where
    E: HbmDma,
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    SrcElem: ConstMapping + 'static,
    DstChips: ConstMapping,
    HbmElem: ConstMapping + 'static,
{
    type Row<X, H> = Symbol<PrefixAxis<X, H>>;
    type Tail<X, E, H> = Symbol<PrefixTail<X, E, H>>;
    type Before<X, E, H> = Symbol<PrefixBefore<X, E, H>>;
    type After<X, E, H> = Symbol<PrefixAfter<X, E, H>>;
    type RowTop<R> = Padding<Resize<R, Broadcast<1>>, Symbol<SizeOf<R>>, { PaddingKind::Top }>;
    type RowBot<R> = Padding<Resize<R, Broadcast<1>>, Symbol<SizeOf<R>>, { PaddingKind::Bottom }>;

    if const { HbmElem::MAP.leading_disjoint_size(Row::<SrcChips, HbmElem>::MAP) == SrcChips::SIZE }
    {
        for row in 0..prefix {
            // SAFETY: SrcElem::SIZE == Row * Tail; preserves element count and row-major order.
            let src_r = unsafe {
                input
                    .view()
                    .reshape::<SrcChips, m![{ Row<SrcChips, HbmElem> }, { Tail<SrcChips, SrcElem, HbmElem> }]>()
            }
            .tile::<
                Row<SrcChips, HbmElem>,
                1,
                m![{ RowTop<Row<SrcChips, HbmElem>> }, { Tail<SrcChips, SrcElem, HbmElem> }],
            >(row);
            // SAFETY: HbmElem::SIZE == N * Row * Tail and N == SrcChips::SIZE == DstChips::SIZE.
            let dst_r = unsafe {
                dst.view_mut().reshape::<
                    EveryChip<SrcChips>,
                    m![{ SrcChips }, { Row<SrcChips, HbmElem> }, { Tail<SrcChips, SrcElem, HbmElem> }],
                >()
            }
            .tile::<
                Row<SrcChips, HbmElem>,
                1,
                m![{ SrcChips }, { RowBot<Row<SrcChips, HbmElem>> }, { Tail<SrcChips, SrcElem, HbmElem> }],
            >(row);
            E::copy(device, src_r, dst_r);
        }
    } else {
        for row in 0..prefix {
            // SAFETY: SrcElem::SIZE == Row * Before * After; preserves element count and order.
            let src_r = unsafe {
                input.view().reshape::<SrcChips, m![
                    { Row<SrcChips, HbmElem> },
                    { Before<SrcChips, SrcElem, HbmElem> },
                    { After<SrcChips, SrcElem, HbmElem> }
                ]>()
            }
            .tile::<Row<SrcChips, HbmElem>, 1, m![
                { RowTop<Row<SrcChips, HbmElem>> },
                { Before<SrcChips, SrcElem, HbmElem> },
                { After<SrcChips, SrcElem, HbmElem> }
            ]>(row);
            // SAFETY: HbmElem::SIZE == Row * Before * N * After and N == SrcChips::SIZE.
            let dst_r = unsafe {
                dst.view_mut().reshape::<EveryChip<SrcChips>, m![
                    { Row<SrcChips, HbmElem> },
                    { Before<SrcChips, SrcElem, HbmElem> },
                    { SrcChips },
                    { After<SrcChips, SrcElem, HbmElem> }
                ]>()
            }
            .tile::<Row<SrcChips, HbmElem>, 1, m![
                { RowBot<Row<SrcChips, HbmElem>> },
                { Before<SrcChips, SrcElem, HbmElem> },
                { SrcChips },
                { After<SrcChips, SrcElem, HbmElem> }
            ]>(row);
            E::copy(device, src_r, dst_r);
        }
    }
}

fn all_gather_hbm<E, D, SrcChips, SrcElem, DstChips, HbmElem>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DstChips, HbmElem>,
    input: &HbmTensor<D, SrcChips, SrcElem>,
    prefix: usize,
) where
    E: HbmDma,
    D: MaterializableScalar,
    SrcChips: ConstMapping + 'static,
    SrcElem: ConstMapping + 'static,
    DstChips: ConstMapping,
    HbmElem: ConstMapping + 'static,
{
    const {
        assert!(
            SrcChips::SIZE >= 2 && DstChips::SIZE == SrcChips::SIZE,
            "AllGather chip count must match destination width"
        );
        assert!(
            HbmElem::MAP.disjoint_axis(SrcChips::MAP).is_some(),
            "AllGather prefix requires a named non-chip leading axis"
        );
    }
    if prefix >= PrefixAxis::<SrcChips, HbmElem>::SIZE {
        if const { HbmElem::MAP.contains_map(SrcChips::MAP) } {
            hbm_gather::<E, _, _, _, _, _, HbmElem>(device, input, dst);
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
            hbm_gather::<E, _, _, _, _, _, Joined<SrcChips, SrcElem, HbmElem>>(device, input, dst);
        }
        return;
    }
    hbm_gather_rows::<E, _, _, _, _, _>(device, input, dst, prefix)
}

fn slice_gather_n<E, D, X, R, T, DX, DE, const OFF: usize, const LEN: usize>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DX, DE>,
    src: &HbmTensor<D, X, Pair<R, T>>,
    prefix: usize,
) where
    E: HbmDma,
    D: MaterializableScalar,
    X: M + 'static,
    R: M + 'static,
    T: M + 'static,
    DX: M,
    DE: M,
{
    type RowTop<R> = Padding<Resize<R, Broadcast<1>>, Symbol<SizeOf<R>>, { PaddingKind::Top }>;
    type RowBot<R> = Padding<Resize<R, Broadcast<1>>, Symbol<SizeOf<R>>, { PaddingKind::Bottom }>;
    type WinTop<R, const LEN: usize> =
        Padding<Resize<R, Broadcast<LEN>>, Symbol<SizeOf<R>>, { PaddingKind::Top }>;
    type WinBot<R, const LEN: usize> =
        Padding<Resize<R, Broadcast<LEN>>, Symbol<SizeOf<R>>, { PaddingKind::Bottom }>;
    if prefix >= LEN {
        let src_w = src
            .view()
            .tile::<R, LEN, m![{ WinTop<R, LEN> }, { T }]>(OFF);
        // SAFETY: N == X::SIZE == DX::SIZE and DE::SIZE == X::SIZE * R::SIZE * T::SIZE.
        let dst_w = unsafe {
            dst.view_mut()
                .reshape::<EveryChip<X>, m![{ X }, { R }, { T }]>()
        }
        .tile::<R, LEN, m![{ X }, { WinBot<R, LEN> }, { T }]>(OFF);
        E::copy(device, src_w, dst_w);
    } else {
        for row in 0..prefix {
            let src_r = src.view().tile::<R, 1, m![{ RowTop<R> }, { T }]>(OFF + row);
            // SAFETY: N == X::SIZE == DX::SIZE and DE::SIZE == X::SIZE * R::SIZE * T::SIZE.
            let dst_r = unsafe {
                dst.view_mut()
                    .reshape::<EveryChip<X>, m![{ X }, { R }, { T }]>()
            }
            .tile::<R, 1, m![{ X }, { RowBot<R> }, { T }]>(OFF + row);
            E::copy(device, src_r, dst_r);
        }
    }
}

fn slice_gather<E, D, X, R, T, DX, DE, const OFF: usize, const LEN: usize>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DX, DE>,
    src: &HbmTensor<D, X, Pair<R, T>>,
    prefix: usize,
) where
    E: HbmDma,
    D: MaterializableScalar,
    X: M + 'static,
    R: M + 'static,
    T: M + 'static,
    DX: M,
    DE: M,
{
    const {
        assert!(
            matches!(X::SIZE, 2 | 4 | 8) && DX::SIZE == X::SIZE,
            "AllGather requires 2, 4, or 8 chips with matching destination width"
        );
        assert!(
            DE::SIZE == X::SIZE * Pair::<R, T>::SIZE,
            "AllGather destination elements must equal chips * local elements"
        );
        assert!(
            LEN > 0 && OFF + LEN <= R::SIZE,
            "AllGather slice exceeds row capacity"
        );
    }
    slice_gather_n::<E, _, _, _, _, _, _, OFF, LEN>(device, dst, src, prefix)
}

fn window_gather_n<E, D, X, R, T, DX, DE, const LEN: usize>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DX, DE>,
    src: &HbmTensor<D, X, Pair<R, T>>,
    offset: usize,
) where
    E: HbmDma,
    D: MaterializableScalar,
    X: M + 'static,
    R: M + 'static,
    T: M + 'static,
    DX: M,
    DE: M,
{
    type WinTop<R, const LEN: usize> =
        Padding<Resize<R, Broadcast<LEN>>, Symbol<SizeOf<R>>, { PaddingKind::Top }>;
    type WinBot<R, const LEN: usize> =
        Padding<Resize<R, Broadcast<LEN>>, Symbol<SizeOf<R>>, { PaddingKind::Bottom }>;
    let src_w = src
        .view()
        .tile::<R, LEN, m![{ WinTop<R, LEN> }, { T }]>(offset);
    // SAFETY: N == X::SIZE == DX::SIZE and DE::SIZE == X::SIZE * R::SIZE * T::SIZE.
    let dst_w = unsafe {
        dst.view_mut()
            .reshape::<EveryChip<X>, m![{ X }, { R }, { T }]>()
    }
    .tile::<R, LEN, m![{ X }, { WinBot<R, LEN> }, { T }]>(offset);
    E::copy(device, src_w, dst_w);
}

fn window_gather<E, D, X, R, T, DX, DE, const LEN: usize>(
    device: &mut Device,
    dst: &mut HbmTensor<D, DX, DE>,
    src: &HbmTensor<D, X, Pair<R, T>>,
    offset: usize,
) where
    E: HbmDma,
    D: MaterializableScalar,
    X: M + 'static,
    R: M + 'static,
    T: M + 'static,
    DX: M,
    DE: M,
{
    const {
        assert!(
            matches!(X::SIZE, 2 | 4 | 8) && DX::SIZE == X::SIZE,
            "AllGather requires 2, 4, or 8 chips with matching destination width"
        );
        assert!(
            DE::SIZE == X::SIZE * Pair::<R, T>::SIZE,
            "AllGather destination elements must equal chips * local elements"
        );
        assert!(
            LEN > 0 && R::SIZE.is_multiple_of(LEN),
            "AllGather TileWindow length must divide row capacity"
        );
    }
    window_gather_n::<E, _, _, _, _, _, _, LEN>(device, dst, src, offset)
}

const fn max_pow2_div(n: usize, cap: usize) -> usize {
    let mut p = 1;
    while p * 2 <= cap && n.is_multiple_of(p * 2) {
        p *= 2;
    }
    p
}

fn sum_dm_pair<In: Float, Out: Float, X: M, C: M, S: M, E: M>(
    device: &mut Device,
    a: &DmTensor<In, X, C, S, E>,
    b: &DmTensor<In, X, C, S, E>,
) -> DmTensor<Out, X, C, S, E> {
    let stream = device
        .main
        .begin_interleaved::<Term, _, _, _, _, _>(a.view(), b.view())
        .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ E } / 8]>()
        .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_final();
    Out::commit(stream)
}

fn cast_dm_f32<In: Float, X: M, C: M, S: M, E: M>(
    device: &mut Device,
    src: &DmTensor<In, X, C, S, E>,
) -> DmTensor<f32, X, C, S, E> {
    device
        .main
        .begin(src.view())
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::{HbmBuffer, launch};

    axes![Chips = 4, Peers = 4, Rows = 64, Passes = 4, Width = 128];

    fn verify_collectives(
        device: &mut Device,
        local: &HbmTensor<bf16, m![Chips], m![Rows, Width]>,
        gathered: HbmTensor<bf16, m![4], m![Chips, Rows, Width]>,
        a2a_in: &HbmTensor<bf16, m![Chips], m![Peers, Width]>,
        a2a_pass_in: &HbmTensor<bf16, m![Chips], m![Peers, Passes, Width]>,
        a2a_pass_dst: HbmTensor<bf16, m![Peers], m![Chips, Passes, Width]>,
        a2a_win_in: &HbmTensor<bf16, m![Chips], m![Peers, Rows, Width]>,
        a2a_win_dst: HbmTensor<bf16, m![Peers], m![Chips, Rows, Width]>,
        rs_in: &HbmTensor<bf16, m![Chips], m![Peers, Rows, Width]>,
    ) {
        type GatherDst = HbmTensor<bf16, m![4], m![Chips, Rows, Width]>;
        type A2aDst = HbmTensor<bf16, m![Peers], m![Chips, Width]>;
        type RsDst = HbmTensor<bf16, m![Chips], m![Rows, Width]>;

        let _: GatherDst = Transfer::<GatherDst, AllGather<Pdma>>::new().forward(device, local);
        let _: GatherDst =
            Transfer::<GatherDst, AllGather<Pdma>>::new().forward(device, (local, 16));
        let _: GatherDst = Transfer::<GatherDst, AllGather<Pdma>>::new()
            .forward(device, (gathered, local, SlicePrefix::<0, 32>, 16));
        let _: A2aDst = Transfer::<A2aDst, AllToAll<Tdma>>::new().forward(device, a2a_in);
        let _: A2aDst = Transfer::<A2aDst, AllToAll<Pdma>>::new().forward(device, a2a_in);
        let _ =
            Transfer::<HbmTensor<bf16, m![Peers], m![Chips, Passes, Width]>, AllToAll<Pdma>>::new()
                .forward(device, (a2a_pass_dst, a2a_pass_in, SlicePrefix::<1, 1>));
        let _ =
            Transfer::<HbmTensor<bf16, m![Peers], m![Chips, Rows, Width]>, AllToAll<Pdma>>::new()
                .forward(device, (a2a_win_dst, a2a_win_in, SlicePrefix::<0, 32>, 16));
        let _: RsDst = Transfer::<RsDst, ReduceScatter<Tdma>>::new().forward(device, rs_in);
        let _: RsDst = Transfer::<RsDst, ReduceScatter<Pdma>>::new().forward(device, rs_in);
    }

    axes![Source = 2, Target = 2, Lines = 8, Channels = 32];

    type Sent = HbmTensor<bf16, m![Source], m![Target, Lines, Channels]>;
    type Received = HbmTensor<bf16, m![Target], m![Source, Lines, Channels]>;

    #[device(chip = 2)]
    fn exchange_line<E>(device: &mut Device, input: &Sent, _: &PhantomData<E>) -> Received
    where
        AllToAll<E>: TransferMethod,
        Transfer<Received, AllToAll<E>>:
            for<'a> Module<(Received, &'a Sent, SlicePrefix<5, 1>), Output = Received>,
    {
        Transfer::<Received, AllToAll<E>>::new()
            .forward(device, (HbmTensor::new(), input, SlicePrefix))
    }

    #[device(chip = 2)]
    fn exchange_prefix<E>(
        device: &mut Device,
        input: &Sent,
        count: &crate::tensor::scalar::Value<m![Source]>,
        _: &PhantomData<E>,
    ) -> Received
    where
        AllToAll<E>: TransferMethod,
        Transfer<Received, AllToAll<E>>:
            for<'a> Module<(Received, &'a Sent, SlicePrefix<2, 4>, usize), Output = Received>,
    {
        let count = count.extent::<m![Lines]>();
        Transfer::<Received, AllToAll<E>>::new()
            .forward(device, (HbmTensor::new(), input, SlicePrefix, count))
    }

    fn sent(index: usize) -> bf16 {
        bf16::from_bits(0x3c00 + index as u16)
    }

    async fn buffers(device: &mut Device) -> (Sent, Received) {
        let size = 4 * Lines::SIZE * Channels::SIZE;
        let input =
            HostTensor::<bf16, m![Source, Target, Lines, Channels]>::from_vec((0..size).map(sent))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        // The other chip writes the output, so its buffer is shared.
        let mut output: Received = HbmBuffer::alloc_shared(device, size / 2 * size_of::<bf16>())
            .unwrap()
            .try_into()
            .unwrap();
        HostTensor::<bf16, m![Target, Source, Lines, Channels]>::from_vec(std::iter::repeat_n(
            bf16::from_f32(-3.0),
            size,
        ))
        .to_hbm(&mut device.pdma)
        .output(&mut output)
        .await
        .unwrap();
        (input, output)
    }

    async fn assert_exchanged(
        device: &mut Device,
        output: &Received,
        lines: std::ops::Range<usize>,
    ) {
        let output = output
            .to_host::<m![Target, Source, Lines, Channels]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let block = Lines::SIZE * Channels::SIZE;
        for (at, got) in output.iter().enumerate() {
            let (target, source, rest) = (at / (2 * block), at / block % 2, at % block);
            let want = if lines.contains(&(rest / Channels::SIZE)) {
                sent((2 * source + target) * block + rest)
            } else {
                bf16::from_f32(-3.0)
            };
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "lines {lines:?}: target {target} source {source} element {rest}"
            );
        }
    }

    async fn exchanges_selected_lines<E>(device: &mut Device)
    where
        E: DeviceSend,
        AllToAll<E>: TransferMethod,
        Transfer<Received, AllToAll<E>>: for<'a> Module<(Received, &'a Sent, SlicePrefix<5, 1>), Output = Received>
            + for<'a> Module<(Received, &'a Sent, SlicePrefix<2, 4>, usize), Output = Received>,
    {
        let method = PhantomData::<E>;
        let (input, mut output) = buffers(device).await;
        launch(exchange_line, (&mut *device, &input, &method))
            .output(&mut output)
            .await
            .unwrap();
        assert_exchanged(device, &output, 5..6).await;
        for count in [0, 1, 3, 4, 8] {
            let (input, mut output) = buffers(device).await;
            let rows = HostTensor::<i32, m![Source]>::from_vec([count as i32; 2])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            launch(exchange_prefix, (&mut *device, &input, &rows, &method))
                .output(&mut output)
                .await
                .unwrap();
            assert_exchanged(device, &output, 2..2 + count.min(4)).await;
        }
    }

    /// A sliced exchange sends each chip its lines of the slice and leaves every other line alone.
    #[tokio::test(flavor = "current_thread")]
    async fn all_to_all_exchanges_only_selected_lines() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        exchanges_selected_lines::<Tdma>(&mut device).await;
        exchanges_selected_lines::<Pdma>(&mut device).await;
    }

    axes![Panels = 4];

    type Paneled = HbmTensor<bf16, m![Target], m![Source, Panels, Lines, Channels]>;

    #[device(chip = 2)]
    fn exchange_panel(
        device: &mut Device,
        input: &Sent,
        panel: &crate::tensor::scalar::Value<m![Source]>,
    ) -> Paneled {
        let panel = panel.extent::<m![Panels]>();
        let input: DmTensor<bf16, m![Source], m![Target], m![Lines # 256], m![Channels]> =
            input.to_dm(&mut device.tdma);
        // SAFETY: both names number the two chips.
        let output: HbmTensor<bf16, m![Source], m![Target, Panels, Lines, Channels]> =
            Transfer::<_, AllToAll<Tdma>>::new().forward(device, (HbmTensor::new(), panel, &input));
        unsafe { output.reshape() }
    }

    /// A panel exchange sends each cluster's rows to its chip and leaves the other panels alone.
    #[tokio::test(flavor = "current_thread")]
    async fn all_to_all_writes_only_its_panel() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 2, pes: 8 });
        let block = Lines::SIZE * Channels::SIZE;
        let size = 4 * Panels::SIZE * block;
        for panel in 0..Panels::SIZE {
            let (input, _) = buffers(&mut device).await;
            let mut output: Paneled =
                HbmBuffer::alloc_shared(&mut device, size / 2 * size_of::<bf16>())
                    .unwrap()
                    .try_into()
                    .unwrap();
            HostTensor::<bf16, m![Target, Source, Panels, Lines, Channels]>::from_vec(
                std::iter::repeat_n(bf16::from_f32(-3.0), size),
            )
            .to_hbm(&mut device.pdma)
            .output(&mut output)
            .await
            .unwrap();
            let at = HostTensor::<i32, m![Source]>::from_vec([panel as i32; 2])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            launch(exchange_panel, (&mut device, &input, &at))
                .output(&mut output)
                .await
                .unwrap();
            let output = output
                .to_host::<m![Target, Source, Panels, Lines, Channels]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for (index, got) in output.iter().enumerate() {
                let (slot, rest) = (index / block, index % block);
                let (target, source) = (slot / (2 * Panels::SIZE), slot / Panels::SIZE % 2);
                let want = if slot % Panels::SIZE == panel {
                    sent((2 * source + target) * block + rest)
                } else {
                    bf16::from_f32(-3.0)
                };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "panel {panel}: target {target} source {source} slot {slot} element {rest}"
                );
            }
        }
    }

    /// Every collective type-checks over both `Tdma` and `Pdma` where it supports them.
    #[test]
    fn collectives_type_check() {
        let _ = verify_collectives;
    }
}
