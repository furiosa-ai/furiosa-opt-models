//! [`Load`] of [`Bf16Rounded`] leaves: FP32 values of BF16 precision.

use crate::Error;
use crate::checkpoint::load::{Layers, Target};
use crate::checkpoint::{Load, Loader, Reader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::parameters::Bf16Rounded;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

/// Projects an FP32 value onto BF16 precision while keeping the FP32 representation.
pub(super) fn round_f32(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

impl<C: M + 'static, A: AxisName, E: M + 'static, X: Memory> Load for Bf16Rounded<C, m![A], X, E>
where
    X::Tensor<f32, C, E>: Target<Reader<HostTensor<f32, m![{ C }, { E }]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let tensor = l.leaf(|l| {
                l.expect_shape(&[A::SIZE])?;
                Ok(l.host::<f32, m![A], m![{ C }, { E }]>()?
                    .map(|host| HostTensor::from_vec(host.into_vec().into_iter().map(round_f32))))
            })?;
            Ok(Self::new(tensor))
        })
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, X: Memory> Target<Reader<Vec<f32>>>
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<Reader<Vec<f32>>>,
{
    fn depth() -> Option<usize> {
        <X::Tensor<f32, C, E> as Target<Reader<Vec<f32>>>>::depth()
    }

    fn fill(layers: Layers<Reader<Vec<f32>>>) -> Self {
        let rounded =
            layers.map(|values| values.map(|values| values.into_iter().map(round_f32).collect()));
        Self::new(<X::Tensor<f32, C, E> as Target<Reader<Vec<f32>>>>::fill(
            rounded,
        ))
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, L: M + 'static, X: Memory>
    Target<Reader<HostTensor<f32, L>>> for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<Reader<HostTensor<f32, L>>>,
{
    fn depth() -> Option<usize> {
        <X::Tensor<f32, C, E> as Target<Reader<HostTensor<f32, L>>>>::depth()
    }

    fn fill(layers: Layers<Reader<HostTensor<f32, L>>>) -> Self {
        let rounded = layers.map(|host| {
            host.map(|host| HostTensor::from_vec(host.into_vec().into_iter().map(round_f32)))
        });
        Self::new(<X::Tensor<f32, C, E> as Target<
            Reader<HostTensor<f32, L>>,
        >>::fill(rounded))
    }
}
