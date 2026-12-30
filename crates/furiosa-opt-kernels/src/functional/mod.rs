//! The functions of a model over the [`primitives`](super::primitives), one module a function of
//! `torch.nn.functional`.

#![deny(clippy::arbitrary_source_item_ordering)]

use furiosa_opt_std::prelude::{DeviceSend, HostTensor, M, Pair, m};

use crate::tensor::memory::Transfer;

pub mod activation;
pub mod attention;
pub mod collective;
pub mod convolution;
pub mod embedding;
pub mod linear;
pub mod normalization;
pub mod quantization;
pub mod rotary;
pub mod routing;
pub(crate) mod scalar;
pub mod shape;

/// A module's input taken up to its first boundary, where it returns its state; given back, the
/// state runs the next step, and the state types refuse any other order at compile time.
pub(crate) struct Begin<T>(pub(crate) T);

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
