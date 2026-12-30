//! What a primitive runs on: the engine that carries its values, and a device's Tensor Units.

use core::marker::{ConstParamTy, PhantomData};
use core::mem::transmute;

use furiosa_opt_std::prelude::*;

/// Slices of a cluster.
pub(crate) const SLICES: usize = 256;

/// Bytes of the vector register file a slice holds.
pub(crate) const VRF: usize = 8192;

/// Bytes of the tensor register file a slice holds.
pub(crate) const TRF: usize = 65_536;

/// How values travel, in one command.
#[derive(Debug, PartialEq, Eq, ConstParamTy)]
pub enum Transport {
    /// A pass of a Tensor Unit in which every value stays in its slice.
    Direct(Tu),
    /// A pass whose values change slices at the switch of the cluster.
    Switch(Tu),
    /// A pass that ends in the transpose engine, which turns lanes into packets.
    Te(Tu),
    /// The tensor DMA of a chip, between HBM and data memory.
    Tdma,
    /// The PCIe DMA, between the HBM of chips.
    Pdma,
}

/// The first `.0` positions of `Row`, a number known at run time.
#[derive(Clone, Copy, Debug)]
pub struct Prefix<Row>(pub usize, PhantomData<fn() -> Row>);

impl<Row> Prefix<Row> {
    pub const fn new(count: usize) -> Self {
        Self(count, PhantomData)
    }
}

/// The context of the Tensor Unit `T` of `device`, for a pass that runs on either.
pub(crate) fn unit<const T: Tu>(device: &mut Device) -> &mut TuContext<T> {
    // SAFETY: each arm is taken where `T` is its unit, so the type it names is its own.
    unsafe {
        match T {
            Tu::Main => {
                transmute::<&mut TuContext<{ Tu::Main }>, &mut TuContext<T>>(&mut device.main)
            }
            Tu::Sub => transmute::<&mut TuContext<{ Tu::Sub }>, &mut TuContext<T>>(&mut device.sub),
        }
    }
}
