//! Whole BF16 projection matrices in the local layout of a tensor-parallel projection.

use core::{borrow::Borrow, marker::PhantomData};
use furiosa_opt_std::prelude::*;

/// A chip-local numerical projection partitioned from a whole `[WholeOut, WholeIn]` matrix.
/// Exactly one axis may be partitioned, into one equal consecutive share per chip.
#[derive(DeviceSend)]
pub struct Sharded<In: AxisName, Out: AxisName, WholeIn: AxisName, WholeOut: AxisName, C: M, T> {
    pub tensor: T,
    pub shape: PhantomData<fn() -> (In, Out, WholeIn, WholeOut, C)>,
}

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M, T>
    Sharded<In, Out, WI, WO, C, T>
where
    T: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
{
    /// The matrix in the local axes the contraction reads on each chip.
    pub(crate) fn tensor(&self) -> &HbmTensor<bf16, C, m![Out, In]> {
        self.tensor.borrow()
    }
}
