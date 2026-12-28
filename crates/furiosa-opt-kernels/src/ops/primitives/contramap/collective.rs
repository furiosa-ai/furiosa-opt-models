//! Transfers between clusters ([`ClusterSwap`]) and between chips ([`AllGather`], [`AllToAll`],
//! [`Peer`], [`ChipShard`], [`Halves`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Contramap, check_dm_bounds};
use crate::Module;
use crate::ops::primitives::method::{self, Pdma, Tdma, TransferMethod};
use crate::tensor::map::{ConstMapping, SizeOf};

mod sealed {
    pub trait Sealed {}
}

type EveryChip<Chips> = Resize<Broadcast<8>, Symbol<SizeOf<Chips>>>;
type FromTwo<Two> = m![{ Two } = 1 # 2];
type IntoTwo<Two> = m![{ Two } = 1 #{!} 2];

type Joined<X, C, S, E, H> = m![
    { H } / ({ Symbol<JoinDim<{ JoinPart::Tail }, X, C, S, E, H>> }),
    { X },
    ({ Symbol<JoinDim<{ JoinPart::Axis }, X, C, S, E, H>> })
        % ({ Symbol<JoinDim<{ JoinPart::Half }, X, C, S, E, H>> }),
    { H } % ({ Symbol<JoinDim<{ JoinPart::Inner }, X, C, S, E, H>> })
];

type OuterJoined<X, C, S, E, H> = m![
    { X },
    ({ Symbol<JoinDim<{ JoinPart::OuterAxis }, X, C, S, E, H>> })
        % ({ Symbol<JoinDim<{ JoinPart::OuterHalf }, X, C, S, E, H>> })
        / ({ Symbol<JoinDim<{ JoinPart::OuterChunk }, X, C, S, E, H>> }),
    { H } % ({ Symbol<JoinDim<{ JoinPart::OuterRest }, X, C, S, E, H>> })
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
enum JoinPart {
    Axis,
    Half,
    Inner,
    OuterAxis,
    OuterChunk,
    OuterHalf,
    OuterRest,
    Tail,
}

#[derive(Clone, Debug)]
struct JoinDim<const PART: JoinPart, X, C, S, E, H>(PhantomData<(X, C, S, E, H)>);

impl<
    const PART: JoinPart,
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
> AxisName for JoinDim<PART, X, C, S, E, H>
{
    const NAME: Ident = match PART {
        JoinPart::Axis => resolve_join::<X, C, S, E, H>().0,
        JoinPart::Half => Ident::new("JoinHalf"),
        JoinPart::Inner => Ident::new("JoinInner"),
        JoinPart::Tail => Ident::new("JoinTail"),
        JoinPart::OuterAxis => resolve_outer::<X, C, S, E, H>().0,
        JoinPart::OuterHalf => Ident::new("OuterHalf"),
        JoinPart::OuterChunk => Ident::new("OuterChunk"),
        JoinPart::OuterRest => Ident::new("OuterRest"),
    };
    const SIZE: usize = match PART {
        JoinPart::Axis => resolve_join::<X, C, S, E, H>().1,
        JoinPart::Half => resolve_join::<X, C, S, E, H>().2,
        JoinPart::Inner => resolve_join::<X, C, S, E, H>().3,
        JoinPart::Tail => {
            let (_, _, half, inner) = resolve_join::<X, C, S, E, H>();
            X::SIZE * half * inner
        }
        JoinPart::OuterAxis => resolve_outer::<X, C, S, E, H>().1,
        JoinPart::OuterHalf => resolve_outer::<X, C, S, E, H>().2,
        JoinPart::OuterChunk => resolve_outer::<X, C, S, E, H>().3,
        JoinPart::OuterRest => resolve_outer::<X, C, S, E, H>().4,
    };
}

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
impl method::sealed::Sealed for AllToAll<Pdma> {}

impl TransferMethod for ClusterSwap {}
impl TransferMethod for AllGather<Tdma> {}
impl TransferMethod for AllGather<Pdma> {}
impl TransferMethod for AllToAll<Pdma> {}

/// Runtime-offset fixed-length row window `[offset..offset + LEN]` for looped HBM collectives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileWindow<const LEN: usize>(pub usize);

/// Compile-time validated static chip permutation (`order[dst_chip] = src_chip`).
pub trait ChipPermutation: sealed::Sealed + Copy + Default + 'static {
    const CHIPS: usize;
    const ORDER: &'static [usize];
}

/// Four-chip cross-pair swap `[2, 3, 0, 1]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Cross4;

/// Two-chip peer swap `[1, 0]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Swap2;

/// Four-chip adjacent-pair swap `[1, 0, 3, 2]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Swap4;

impl sealed::Sealed for Cross4 {}
impl sealed::Sealed for Swap2 {}
impl sealed::Sealed for Swap4 {}

impl ChipPermutation for Cross4 {
    const CHIPS: usize = 4;
    const ORDER: &'static [usize] = &[2, 3, 0, 1];
}

impl ChipPermutation for Swap2 {
    const CHIPS: usize = 2;
    const ORDER: &'static [usize] = &[1, 0];
}

impl ChipPermutation for Swap4 {
    const CHIPS: usize = 4;
    const ORDER: &'static [usize] = &[1, 0, 3, 2];
}

/// Pure inter-chip permutation (`Tdma` DM->DM, `Pdma` HBM->HBM).
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Peer<Permutation, Dst, Method: TransferMethod = Tdma>(
    PhantomData<fn() -> (Permutation, Dst, Method)>,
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

/// Splits two chips' halves: chip `c` keeps cluster `c`, and sends the other to its peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipShard;

/// A tensor of this chip in HBM, and the other chip's.
#[derive(DeviceSend)]
pub struct Halves<D: Scalar, Chips: M, E: M> {
    pub own: HbmTensor<D, Chips, E>,
    pub peer: HbmTensor<D, Chips, E>,
}

/// Keeps `.0` and receives what the other chip sent: its `.1`, or its `.0` when there is none.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SendHalves;

/// Lands both chips' halves of the features in every slice group that multiplies them.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct LandHalves;

/// Writes the cluster that holds this chip's half to `.1`, and the other cluster to `.2`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct SplitHalves;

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

impl<D, Chips, Cluster, Slice, SrcElem, DstElem>
    Module<&DmTensor<D, Chips, Cluster, Slice, SrcElem>>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, DstElem>, ClusterSwap>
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
    for Contramap<HbmTensor<D, DstChips, HbmElem>, AllGather<Tdma>>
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
            input.view().to_hbm_view(
                &mut device.tdma,
                every_chip::<_, SrcChips, _, _, HbmElem>(&mut dst),
            );
        } else if const { joins_outer::<SrcChips, Cluster, Slice, Elem, HbmElem>() } {
            input.view().to_hbm_view(
                &mut device.tdma,
                every_chip::<_, SrcChips, _, _, OuterJoined<SrcChips, Cluster, Slice, Elem, HbmElem>>(
                    &mut dst,
                ),
            );
        } else {
            check_join::<SrcChips, Cluster, Slice, Elem, HbmElem>();
            input.view().to_hbm_view(
                &mut device.tdma,
                every_chip::<_, SrcChips, _, _, Joined<SrcChips, Cluster, Slice, Elem, HbmElem>>(
                    &mut dst,
                ),
            );
        }
        dst
    }
}

impl<D, SrcChips, SrcElem, DstChips, HbmElem, E> Module<&HbmTensor<D, SrcChips, SrcElem>>
    for Contramap<HbmTensor<D, DstChips, HbmElem>, AllGather<E>>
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
            E::copy(
                device,
                input.view(),
                every_chip::<_, SrcChips, _, _, HbmElem>(&mut dst),
            );
        } else {
            check_join::<SrcChips, Broadcast<1>, Broadcast<1>, SrcElem, HbmElem>();
            E::copy(
                device,
                input.view(),
                every_chip::<
                    _,
                    SrcChips,
                    _,
                    _,
                    Joined<SrcChips, Broadcast<1>, Broadcast<1>, SrcElem, HbmElem>,
                >(&mut dst),
            );
        }
        dst
    }
}

impl<'a, D, SrcChips, DstChips, Rows, Tile, Inner, E, Gathered, const LEN: usize>
    Module<(
        &'a HbmTensor<D, SrcChips, Pair<Symbol<Rows>, Inner>>,
        TileWindow<LEN>,
    )>
    for Contramap<HbmTensor<D, DstChips, Pair<Gathered, Pair<Symbol<Tile>, Inner>>>, AllGather<E>>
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
        let to = every_chip::<_, SrcChips, _, _, m![{ SrcChips }, Tile, { Inner }]>(&mut dst);
        E::copy(device, from, to);
        dst
    }
}

impl<D, SrcChips, DstChips, Inner, E> Module<&HbmTensor<D, SrcChips, Pair<DstChips, Inner>>>
    for Contramap<HbmTensor<D, DstChips, Pair<SrcChips, Inner>>, AllToAll<E>>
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
        if const { P::CHIPS == 2 } {
            input
                .view()
                .chip_shuffle(const { order_n::<2>(P::ORDER) })
                .to_dm(&mut device.tdma)
        } else {
            input
                .view()
                .chip_shuffle(const { order_n::<4>(P::ORDER) })
                .to_dm(&mut device.tdma)
        }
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
        if const { P::CHIPS == 2 } {
            input.view().hbm_chip_shuffle::<2, { Dma::Pcie }>(
                &mut device.pdma,
                &const { order_n::<2>(P::ORDER) },
            )
        } else {
            input.view().hbm_chip_shuffle::<4, { Dma::Pcie }>(
                &mut device.pdma,
                &const { order_n::<4>(P::ORDER) },
            )
        }
    }
}

/// Writes the half each chip keeps.
impl<'a, D, Chips, HbmElem, Cluster, Slice, Elem>
    Module<(ChipShard, &'a DmTensor<D, Chips, Cluster, Slice, Elem>)>
    for Contramap<HbmTensor<D, Chips, HbmElem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    HbmElem: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, HbmElem>;

    fn forward(
        &self,
        device: &mut Device,
        (_, src): (ChipShard, &'a DmTensor<D, Chips, Cluster, Slice, Elem>),
    ) -> Self::Output {
        let mut dst = Self::Output::new();
        let mut copy = |chip: usize| {
            let kept = dst.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
            src.view()
                .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                .cluster_tile::<Cluster, 1, FromTwo<Cluster>>(chip)
                .to_hbm_view(&mut device.tdma, kept);
        };
        copy(0);
        copy(1);
        dst
    }
}

/// Writes the half each chip sends to every chip, in the slot of its sender.
impl<'a, D, Chips, Sender, Rest, Cluster, Slice, Elem>
    Module<(ChipShard, &'a DmTensor<D, Chips, Cluster, Slice, Elem>)>
    for Contramap<HbmTensor<D, Chips, Pair<Sender, Rest>>, AllGather<Tdma>>
where
    D: MaterializableScalar,
    Chips: M,
    Sender: M,
    Rest: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = HbmTensor<D, Chips, Pair<Sender, Rest>>;

    fn forward(
        &self,
        device: &mut Device,
        (_, src): (ChipShard, &'a DmTensor<D, Chips, Cluster, Slice, Elem>),
    ) -> Self::Output {
        const {
            assert!(
                Sender::SIZE == 2,
                "a slot for each of the two senders is required"
            )
        }
        let mut dst = Self::Output::new();
        let mut sent: DmTensor<D, Chips, m![1 # 2], Slice, Elem> = DmTensor::new();
        let mut copy = |chip: usize| {
            src.view()
                .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                .cluster_tile::<Cluster, 1, FromTwo<Cluster>>(1 - chip)
                .to_dm_view(
                    &mut device.tdma,
                    sent.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip),
                );
        };
        copy(0);
        copy(1);
        // SAFETY: each sender writes only its own slot, on both chips.
        let every = unsafe {
            dst.view_mut()
                .reshape::<Broadcast<2>, m![{ Chips }, { Rest }]>()
        };
        sent.view().to_hbm_view(&mut device.tdma, every);
        dst
    }
}

/// Reads the half each chip's peer sent.
impl<'a, D, Chips, Sender, Rest, Cluster, Slice, Elem>
    Module<(&'a HbmTensor<D, Chips, Pair<Sender, Rest>>, ChipShard)>
    for Contramap<DmTensor<D, Chips, Cluster, Slice, Elem>, Tdma>
where
    D: MaterializableScalar,
    Chips: M,
    Sender: M,
    Rest: M,
    Cluster: M,
    Slice: M,
    Elem: M,
{
    type Output = DmTensor<D, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        (src, _): (&'a HbmTensor<D, Chips, Pair<Sender, Rest>>, ChipShard),
    ) -> Self::Output {
        check_dm_bounds::<Cluster, Slice>();
        let mut dst = Self::Output::new();
        let mut copy = |chip: usize| {
            let received = dst.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip);
            src.view()
                .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                .tile::<Sender, 1, m![{ Sender } = 1 # 2, { Rest }]>(1 - chip)
                .to_dm_view(&mut device.tdma, received);
        };
        copy(0);
        copy(1);
        dst
    }
}

impl<D: MaterializableScalar, Chips: M, E: M>
    Module<(HbmTensor<D, Chips, E>, Option<HbmTensor<D, Chips, E>>)> for SendHalves
{
    type Output = Halves<D, Chips, E>;

    fn forward(
        &self,
        device: &mut Device,
        (own, away): (HbmTensor<D, Chips, E>, Option<HbmTensor<D, Chips, E>>),
    ) -> Self::Output {
        let swap = Peer::<Swap2, HbmTensor<D, Chips, E>, Pdma>::new();
        let peer = match away {
            Some(away) => swap.forward(device, &away),
            None => swap.forward(device, &own),
        };
        Halves { own, peer }
    }
}

impl<D: MaterializableScalar, Chips: M, C: M, B: M, Two: M, Part: M, T: AxisName, I: M>
    Module<(
        &Halves<D, Chips, m![{ Part }, T, { I }]>,
        &mut DmTensor<D, Chips, C, m![{ B }, { Two }, { Part }], m![T, { I }]>,
    )> for LandHalves
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, to): (
            &Halves<D, Chips, m![{ Part }, T, { I }]>,
            &mut DmTensor<D, Chips, C, m![{ B }, { Two }, { Part }], m![T, { I }]>,
        ),
    ) -> Self::Output {
        #[unroll]
        for chip in 0..2 {
            #[unroll]
            for other in 0..2 {
                let half = if other == 0 { &from.own } else { &from.peer };
                half.view()
                    .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                    .to_dm_view(
                        &mut device.tdma,
                        to.view_mut()
                            .chip_tile::<Chips, 1, IntoTwo<Chips>>(chip)
                            .slice_tile::<Two, 1, m![{ B }, { Two } = 1 #{!} 2, { Part }]>(
                                (chip + other) % 2,
                            ),
                    );
            }
        }
    }
}

impl<D: MaterializableScalar, Chips: M, C: M, S: M, SrcE: M, E: M>
    Module<(
        &DmTensor<D, Chips, C, S, SrcE>,
        &mut HbmTensor<D, Chips, E>,
        &mut HbmTensor<D, Chips, E>,
    )> for SplitHalves
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (from, own, away): (
            &DmTensor<D, Chips, C, S, SrcE>,
            &mut HbmTensor<D, Chips, E>,
            &mut HbmTensor<D, Chips, E>,
        ),
    ) -> Self::Output {
        #[unroll]
        for chip in 0..2 {
            #[unroll]
            for kept in 0..2 {
                let to = if kept == 0 { &mut *away } else { &mut *own };
                from.view()
                    .chip_tile::<Chips, 1, FromTwo<Chips>>(chip)
                    .cluster_tile::<C, 1, FromTwo<C>>((chip + kept + 1) % 2)
                    .to_hbm_view(
                        &mut device.tdma,
                        to.view_mut().chip_tile::<Chips, 1, IntoTwo<Chips>>(chip),
                    );
            }
        }
    }
}

fn every_chip<
    D: MaterializableScalar,
    SrcChips: M + 'static,
    DstChips: M,
    DstElem: M,
    ViewElem: M,
>(
    dst: &mut HbmTensor<D, DstChips, DstElem>,
) -> HbmTensorViewMut<'_, D, EveryChip<SrcChips>, ViewElem> {
    // SAFETY: every destination chip receives all source chips' parts.
    unsafe { dst.view_mut().reshape::<EveryChip<SrcChips>, ViewElem>() }
}

fn check_join<
    X: ConstMapping + 'static,
    C: ConstMapping + 'static,
    S: ConstMapping + 'static,
    E: ConstMapping + 'static,
    H: ConstMapping + 'static,
>() {
    const {
        let tail = JoinDim::<{ JoinPart::Tail }, X, C, S, E, H>::SIZE;
        assert!(
            tail > 0
                && H::SIZE.is_multiple_of(tail)
                && JoinDim::<{ JoinPart::Half }, X, C, S, E, H>::SIZE > 0,
            "AllGather [Outer, SrcChips, Half, Inner] -> Full join must preserve HBM element volume"
        );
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

const fn joins_outer<
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    H: ConstMapping,
>() -> bool {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    all.split_outer_join(H::MAP, X::SIZE).is_some()
}

const fn resolve_outer<
    X: ConstMapping,
    C: ConstMapping,
    S: ConstMapping,
    E: ConstMapping,
    H: ConstMapping,
>() -> (Ident, usize, usize, usize, usize) {
    let all = E::MAP.concat(S::MAP).concat(C::MAP);
    match all.split_outer_join(H::MAP, X::SIZE) {
        Some(found) => found,
        None => (Ident::new("SplitOuter"), 1, 1, 1, H::SIZE / X::SIZE),
    }
}

const fn order_n<const N: usize>(order: &[usize]) -> [usize; N] {
    let mut out = [0; N];
    if order.len() == N {
        let mut i = 0;
        while i < N {
            out[i] = order[i];
            i += 1;
        }
    }
    out
}

const fn valid_permutation(order: &[usize], chips: usize) -> bool {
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
