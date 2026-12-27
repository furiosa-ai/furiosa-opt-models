//! Transfers between clusters ([`ClusterSwap`]) and between chips ([`AllGather`], [`AllToAll`],
//! [`Peer`]).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Contramap;
use crate::Module;
use crate::ops::primitives::method::{self, Pdma, Tdma, TransferMethod};
use crate::tensor::map::SizeOf;

pub use peer::{ChipPermutation, Cross4, Peer, Swap2, Swap4};
pub use shard::ChipShard;

mod hbm;
mod outer;
mod partial;
mod peer;
mod shard;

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

/// Compile-time row slice `[OFF, OFF + LEN)` for sliced HBM collectives.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct SlicePrefix<const OFF: usize, const LEN: usize>;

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
