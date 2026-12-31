//! Rotations read from a table of every position's coefficients.

use crate::Module;
use crate::functional::embedding::embedding;
use crate::functional::rotary::group::{Gather, Table, Tempered};
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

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

impl<Position: AxisName, R: AxisName> Module<&HbmTensor<i32, Chip, m![R]>> for Tempered<Position> {
    type Output = HbmTensor<i32, Chip, m![R]>;

    fn forward(
        &self,
        device: &mut Device,
        positions: &HbmTensor<i32, Chip, m![R]>,
    ) -> Self::Output {
        Self::apply(device, positions)
    }
}

impl<Head, Position, Half, All, S> Module<Gather<'_, All, S, Half>>
    for SplitHalf<Head, &Table<Position, Half>>
where
    Head: AxisName,
    Position: AxisName,
    Half: AxisName,
    All: AxisName,
    S: AxisName,
{
    type Output = ();

    fn forward(&self, device: &mut Device, input: Gather<'_, All, S, Half>) {
        const { assert!(Head::SIZE == 2 * Half::SIZE) };
        embedding(device, (input, self.frequency))
    }
}
