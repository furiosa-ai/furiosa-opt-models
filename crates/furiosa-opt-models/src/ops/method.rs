//! Sealed execution methods for transfers and contractions with zero invalid combinations.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::DeviceSend;

mod sealed {
    pub trait Sealed {}
}

/// Tensor Unit context (`Main` or `Sub`).
pub trait TensorUnit: sealed::Sealed + Copy + Default + 'static {}

/// Legal execution method for [`Transfer`](crate::ops::transfer::Transfer).
pub trait TransferMethod: sealed::Sealed + Copy + Default + 'static {}

/// Legal execution method for [`Contract`](crate::ops::linear::contract::Contract) (`Main` only).
pub trait ContractMethod: sealed::Sealed + Copy + Default + 'static {}

/// Main Tensor Unit context (`Tu::Main`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Main;

/// Sub Tensor Unit context (`Tu::Sub`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Sub;

impl sealed::Sealed for Main {}
impl sealed::Sealed for Sub {}
impl TensorUnit for Main {}
impl TensorUnit for Sub {}

/// Direct slice-local register transfer or contraction without intra-cluster switch routing.
///
/// Only `Main` and `Sub` implement [`TensorUnit`]; invalid unit parameters do not compile:
///
/// ```compile_fail,E0277
/// use furiosa_opt_models::ops::method::{Direct, Tdma};
/// let _ = Direct::<Tdma, ()>::new();
/// ```
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Direct<U: TensorUnit = Main, Q = ()>(PhantomData<(U, Q)>);

impl<U: TensorUnit, Q> Direct<U, Q> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Intra-cluster switch routing whose `SwitchConfig` is derived from source and target mappings.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Switch<U: TensorUnit = Main>(PhantomData<U>);

impl<U: TensorUnit> Switch<U> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Intra-chip Tensor DMA (`Dma::Tensor`) moving tensors among HBM, DM, and SPM.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Tdma;

/// Inter-chip PCIe DMA (`Dma::Pcie`) moving tensors between HBM buffers across chips.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Pdma;

/// Compact HBM write followed by multicast TDMA read across clusters and slices.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct HbmMulticast;

/// Pure cross-cluster SRAM exchange (`cluster_swap`); compose with `Add` to reduce.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct ClusterSwap;

/// Per-chip axis-slice SRAM redistribution (`chip_slice`, or fused `chip_shuffle + chip_slice` on `Peer`).
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct ChipSlice;

/// Cross-chip `DM -> Broadcast<N> HBM` all-gather via TDMA.
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct AllGather;

impl<U: TensorUnit> sealed::Sealed for Direct<U> {}
impl<U: TensorUnit, F: crate::ops::scaled::ScaleFormat> sealed::Sealed for Direct<U, F> {}
impl<U: TensorUnit> sealed::Sealed for Switch<U> {}
impl sealed::Sealed for Tdma {}
impl sealed::Sealed for Pdma {}
impl sealed::Sealed for HbmMulticast {}
impl sealed::Sealed for ClusterSwap {}
impl sealed::Sealed for ChipSlice {}
impl sealed::Sealed for AllGather {}

impl<U: TensorUnit> TransferMethod for Direct<U> {}
impl<U: TensorUnit> TransferMethod for Switch<U> {}
impl TransferMethod for Tdma {}
impl TransferMethod for Pdma {}
impl TransferMethod for HbmMulticast {}
impl TransferMethod for ClusterSwap {}
impl TransferMethod for ChipSlice {}
impl TransferMethod for AllGather {}

impl ContractMethod for Direct<Main> {}
impl<F: crate::ops::scaled::ScaleFormat> ContractMethod for Direct<Main, F> {}
impl ContractMethod for Switch<Main> {}
