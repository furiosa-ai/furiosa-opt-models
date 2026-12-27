//! Sealed hardware engines and target binding for device operations.

use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::{Device, DeviceSend, Tu, TuContext};

/// Slices of a cluster.
pub(crate) const SLICES: usize = 256;

/// Bytes of the vector register file a slice holds.
pub(crate) const VRF: usize = 8192;

/// Bytes of the tensor register file a slice holds.
pub(crate) const TRF: usize = 65_536;

pub(super) mod sealed {
    pub trait Sealed {}
}

/// Tensor Unit context (`Main` or `Sub`).
pub trait TensorUnit: sealed::Sealed + Copy + Default + 'static {
    type Context;

    fn context(device: &mut Device) -> &mut Self::Context;
}

/// Legal execution method for `Transfer` operations.
pub trait TransferMethod: sealed::Sealed + Copy + Default {}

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

impl TensorUnit for Main {
    type Context = TuContext<{ Tu::Main }>;

    fn context(device: &mut Device) -> &mut Self::Context {
        &mut device.main
    }
}

impl TensorUnit for Sub {
    type Context = TuContext<{ Tu::Sub }>;

    fn context(device: &mut Device) -> &mut Self::Context {
        &mut device.sub
    }
}

/// Direct slice-local register transfer or contraction without intra-cluster switch routing.
///
/// Only `Main` and `Sub` implement [`TensorUnit`]; invalid unit parameters do not compile:
///
/// ```compile_fail,E0277
/// use furiosa_opt_kernels::ops::primitives::method::{Direct, Tdma};
/// let _ = Direct::<Tdma>::new();
/// ```
#[derive(Clone, Copy, Debug, Default, DeviceSend, PartialEq, Eq)]
pub struct Direct<U: TensorUnit = Main>(PhantomData<U>);

impl<U: TensorUnit> Direct<U> {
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

impl<U: TensorUnit> sealed::Sealed for Direct<U> {}
impl<U: TensorUnit> sealed::Sealed for Switch<U> {}
impl sealed::Sealed for Tdma {}
impl sealed::Sealed for Pdma {}

impl<U: TensorUnit> TransferMethod for Direct<U> {}
impl<U: TensorUnit> TransferMethod for Switch<U> {}
impl TransferMethod for Tdma {}
impl TransferMethod for Pdma {}

impl ContractMethod for Direct<Main> {}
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
