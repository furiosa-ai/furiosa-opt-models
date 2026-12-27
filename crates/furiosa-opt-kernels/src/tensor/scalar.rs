//! Scalars: one value on every chip, or fixed when the kernel compiles.

use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

/// One I32 row index or position, a copy on each chip of `Chips`.
pub type Value<Chips = Chip> = HbmTensor<i32, Chips, m![1]>;

/// An FP32 fixed when the kernel compiles, as its bits: a score multiplier or a norm epsilon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct F32<const BITS: usize>;

impl<const BITS: usize> From<F32<BITS>> for f32 {
    fn from(_: F32<BITS>) -> Self {
        f32::from_bits(
            const {
                assert!(BITS <= u32::MAX as usize);
                BITS as u32
            },
        )
    }
}

impl<const BITS: usize> F32<BITS> {
    /// The value in every element on every chip of `C`, for a leaf a load places, as no
    /// checkpoint stores it.
    pub fn host<C: M + 'static, S: M + 'static>() -> HostTensor<f32, m![{ C }, { S }]> {
        HostTensor::from_vec(vec![f32::from(Self); C::SIZE * S::SIZE])
    }
}
