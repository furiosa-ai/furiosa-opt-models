//! One value on every chip, or one fixed when the kernel compiles.

use furiosa_opt_std::prelude::*;

use super::Chip;
use super::memory::Transfer;

/// A norm's epsilon, an attention scale or a learned gate.
pub type Scalar<D, Chip = m![1]> = HbmTensor<D, Chip, m![1]>;

/// A row index or a position.
pub type Value<Chips = Chip> = HbmTensor<i32, Chips, m![1]>;

/// An FP32 fixed when the kernel compiles, as its bits: a score multiplier or a norm epsilon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Transfer)]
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
