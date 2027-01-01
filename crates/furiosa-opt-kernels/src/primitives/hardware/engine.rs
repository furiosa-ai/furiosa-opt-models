//! What a primitive runs on: the engine that carries its values, and a device's Tensor Units.

use core::marker::{ConstParamTy, PhantomData};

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

/// The Tensor Unit `T`, before the operands of a function that runs on it.
#[derive(Clone, Copy, Debug)]
pub struct Unit<const T: Tu>;

/// The first `.0` positions of `Row`, a number known at run time.
#[derive(Clone, Copy, Debug)]
pub struct Prefix<Row>(pub usize, PhantomData<fn() -> Row>);

impl<Row> Prefix<Row> {
    pub const fn new(count: usize) -> Self {
        Self(count, PhantomData)
    }
}
