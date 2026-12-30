//! [`Load`] of [`Bf16Rounded`] leaves: FP32 values of BF16 precision.

use crate::Error;
use crate::checkpoint::load::{HostReader, Layers, RawReader, Target};
use crate::checkpoint::{Load, Loader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::parameters::Bf16Rounded;
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

/// Projects an FP32 value onto BF16 precision while keeping the FP32 representation.
pub(super) fn round_f32(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

/// Projects every element of `host` onto BF16 precision in FP32 representation.
fn round_host<L: M>(host: HostTensor<f32, L>) -> HostTensor<f32, L> {
    HostTensor::from_vec(host.into_vec().into_iter().map(round_f32))
}

impl<C: M + 'static, A: AxisName, E: M + 'static, X: Memory> Load for Bf16Rounded<C, m![A], X, E>
where
    X::Tensor<f32, C, E>: Target<HostReader<f32, m![{ C }, { E }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let tensor = l.leaf(|l| {
                l.expect_shape(&[A::SIZE])?;
                Ok(l.host::<f32, m![A], m![{ C }, { E }]>()?.map(round_host))
            })?;
            Ok(Self::new(tensor))
        })
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, X: Memory> Target<RawReader<f32>>
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<RawReader<f32>>,
{
    fn depth() -> Option<usize> {
        <X::Tensor<f32, C, E> as Target<RawReader<f32>>>::depth()
    }

    fn fill(layers: Layers<RawReader<f32>>) -> Self {
        let rounded =
            layers.map(|values| values.map(|values| values.into_iter().map(round_f32).collect()));
        Self::new(<X::Tensor<f32, C, E> as Target<RawReader<f32>>>::fill(
            rounded,
        ))
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, L: M + 'static, X: Memory>
    Target<HostReader<f32, L>> for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Target<HostReader<f32, L>>,
{
    fn depth() -> Option<usize> {
        <X::Tensor<f32, C, E> as Target<HostReader<f32, L>>>::depth()
    }

    fn fill(layers: Layers<HostReader<f32, L>>) -> Self {
        let rounded = layers.map(|host| host.map(round_host::<L>));
        Self::new(<X::Tensor<f32, C, E> as Target<HostReader<f32, L>>>::fill(
            rounded,
        ))
    }
}
