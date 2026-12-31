//! Whole BF16 projection matrices in the local layout of a tensor-parallel projection.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::memory::{Dram, Memory, Transfer};

/// A chip-local numerical projection partitioned from a whole `[WholeOut, WholeIn]` matrix, held
/// in memory `Space`.
/// Exactly one axis may be partitioned, into one equal consecutive share per chip.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Sharded<
    In: AxisName,
    Out: AxisName,
    WholeIn: AxisName,
    WholeOut: AxisName,
    C: M + 'static,
    Space: Memory = Dram,
> {
    pub tensor: Space::Tensor<bf16, C, m![Out, In]>,
    pub shape: PhantomData<fn() -> (In, Out, WholeIn, WholeOut, C)>,
}

impl<In: AxisName, Out: AxisName, WI: AxisName, WO: AxisName, C: M + 'static, Space: Memory>
    Sharded<In, Out, WI, WO, C, Space>
where
    Space::Tensor<bf16, C, m![Out, In]>: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
{
    /// The matrix in the local axes the contraction reads on each chip.
    pub(crate) fn tensor(&self) -> &HbmTensor<bf16, C, m![Out, In]> {
        self.tensor.borrow()
    }
}
