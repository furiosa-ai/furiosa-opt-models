//! Sealed execution methods and target binding for device operations.

use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::DeviceSend;

use crate::tensor::scaled::ScaleFormat;

mod sealed {
    pub trait Sealed {}
}

/// Tensor Unit context (`Main` or `Sub`).
pub trait TensorUnit: sealed::Sealed + Copy + Default + 'static {}

/// Legal execution method for `Transfer` operations.
pub trait TransferMethod: sealed::Sealed + Copy + Default + 'static {}

/// Legal execution method for `Contract` operations (`Main` only).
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
/// use furiosa_opt_kernels::ops::method::{Direct, Tdma};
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

impl<U: TensorUnit> sealed::Sealed for Direct<U> {}
impl<U: TensorUnit, F: ScaleFormat> sealed::Sealed for Direct<U, F> {}
impl<U: TensorUnit> sealed::Sealed for Switch<U> {}
impl sealed::Sealed for Tdma {}
impl sealed::Sealed for Pdma {}
impl sealed::Sealed for HbmMulticast {}
impl sealed::Sealed for ClusterSwap {}
impl sealed::Sealed for ChipSlice {}
impl sealed::Sealed for AllGather<Tdma> {}
impl sealed::Sealed for AllGather<Pdma> {}
impl sealed::Sealed for AllToAll<Tdma> {}
impl sealed::Sealed for AllToAll<Pdma> {}
impl sealed::Sealed for ReduceScatter<Tdma> {}
impl sealed::Sealed for ReduceScatter<Pdma> {}

impl<U: TensorUnit> TransferMethod for Direct<U> {}
impl<U: TensorUnit> TransferMethod for Switch<U> {}
impl TransferMethod for Tdma {}
impl TransferMethod for Pdma {}
impl TransferMethod for HbmMulticast {}
impl TransferMethod for ClusterSwap {}
impl TransferMethod for ChipSlice {}
impl TransferMethod for AllGather<Tdma> {}
impl TransferMethod for AllGather<Pdma> {}
impl TransferMethod for AllToAll<Tdma> {}
impl TransferMethod for AllToAll<Pdma> {}
impl TransferMethod for ReduceScatter<Tdma> {}
impl TransferMethod for ReduceScatter<Pdma> {}

impl ContractMethod for Direct<Main> {}
impl<F: ScaleFormat> ContractMethod for Direct<Main, F> {}
impl ContractMethod for Switch<Main> {}

/// Binds an operation `Op` to an explicit destination tensor type `Dst` and execution method `Exec`.
#[derive(DeviceSend)]
pub struct Target<Op, Dst, Exec = Direct<Main>> {
    pub op: Op,
    target: PhantomData<fn() -> (Dst, Exec)>,
}

impl<Op, Dst, Exec> Target<Op, Dst, Exec> {
    pub const fn new(op: Op) -> Self {
        Self {
            op,
            target: PhantomData,
        }
    }
}

impl<Op: Default, Dst, Exec> Default for Target<Op, Dst, Exec> {
    fn default() -> Self {
        Self::new(Op::default())
    }
}

impl<Op: Clone, Dst, Exec> Clone for Target<Op, Dst, Exec> {
    fn clone(&self) -> Self {
        Self::new(self.op.clone())
    }
}

impl<Op: Copy, Dst, Exec> Copy for Target<Op, Dst, Exec> {}

impl<Op: fmt::Debug, Dst, Exec> fmt::Debug for Target<Op, Dst, Exec> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_tuple("Target").field(&self.op).finish()
    }
}

impl<Op: PartialEq, Dst, Exec> PartialEq for Target<Op, Dst, Exec> {
    fn eq(&self, other: &Self) -> bool {
        self.op == other.op
    }
}

impl<Op: Eq, Dst, Exec> Eq for Target<Op, Dst, Exec> {}
