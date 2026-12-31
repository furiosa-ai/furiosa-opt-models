//! The learned rows a stream keeps among its tokens.

use crate::Module;
use crate::functional::embedding::scatter;
use crate::functional::embedding::scatter::At;
pub use crate::functional::embedding::scatter::{RegisterShape, Run};
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// `N` learned rows written over rows `AT..AT + N` of a stream, after its `AT` tokens: the rows of
/// its checkpoint tensor, then zero rows, held as `T`, the HBM tensor or a borrow of it.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Registers<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M = m![1],
    T = HbmTensor<f32, Chips, m![{ Symbol<Run<N>> }, W]>,
    const SHAPE: RegisterShape = { RegisterShape::Flattened },
> {
    pub rows: T,
    pub shape: PhantomData<fn() -> (W, Chips)>,
}

impl<
    W: AxisName,
    R: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M,
    T,
    const SHAPE: RegisterShape,
> Module<HbmTensor<f32, Chips, m![R, W]>> for Registers<W, AT, N, Chips, T, SHAPE>
where
    T: Borrow<HbmTensor<f32, Chips, m![{ Symbol<Run<N>> }, W]>>,
{
    type Output = HbmTensor<f32, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        stream: HbmTensor<f32, Chips, m![R, W]>,
    ) -> Self::Output {
        scatter(device, (stream, self.rows.borrow(), At::<AT>))
    }
}
