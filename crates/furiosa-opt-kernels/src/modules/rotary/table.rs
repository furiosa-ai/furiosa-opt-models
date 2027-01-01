//! Rotations read from a table of every position's coefficients.

use super::{InputHalf, OutputHalf};
use crate::Module;
use crate::tensor::{Chip, memory::Transfer, prelude::*};
use core::marker::PhantomData;

/// The coefficients of every position.
pub(crate) type Table<Position, Half> =
    HbmTensor<bf16, Chip, m![Position, Half, OutputHalf, InputHalf]>;

/// Half-split rotary pairs with a load-time frequency spectrum.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct SplitHalf<Head: AxisName, Frequency = HbmTensor<f32, m![1], m![Head / 2]>> {
    pub frequency: Frequency,
    pub head: PhantomData<Head>,
}

impl<D: Scalar, Head: AxisName, Q: AxisName, K: AxisName, R: AxisName>
    Module<(
        (HbmTensor<D, m![1], m![R, Q]>, HbmTensor<D, m![1], m![R, K]>),
        &HbmTensor<i32, m![1], m![R]>,
    )> for SplitHalf<Head>
{
    type Output = (HbmTensor<D, m![1], m![R, Q]>, HbmTensor<D, m![1], m![R, K]>);

    fn forward(
        &self,
        _: &mut Device,
        _: (Self::Output, &HbmTensor<i32, m![1], m![R]>),
    ) -> Self::Output {
        const {
            assert!(
                Head::SIZE > 0
                    && Head::SIZE % 2 == 0
                    && Q::SIZE % Head::SIZE == 0
                    && K::SIZE % Head::SIZE == 0
            );
        }
        todo!(
            "NPU half-split per-head rotary: angle=position*frequency, FP32 sine/cosine and products, source-dtype output"
        )
    }
}
