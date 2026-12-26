//! H3's video post-quantization convolution folded into the decoder input projection.
//!
//! Each source value rounds through BF16 before the FP64 affine fold.
//! The folded coefficients narrow once to FP32, then split into BF16 parts
//! `[w_hi | w_hi | w_lo | 0]` against the caller's `[z_hi | z_lo | z_hi | 0]` rows.
//! The bias remains FP32. No latent statistics transform is applied.
//! Register and class-token rows belong to the parent tree.

use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::linear::{Affine, Unrounded};
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;

/// The folded input projection with both leaves in memory `X`, replicated on chips `C`.
pub type Input<C = Chip, X = Hbm> =
    Folded<C, <X as Memory>::Tensor<bf16, C, Layout>, <X as Memory>::Tensor<f32, C, BiasLayout>>;

/// A folded BF16 coefficient image and FP32 bias, owned or borrowed.
///
/// Load relative to the video component, where `post_quant_conv.*` and
/// `decoder.x_embedder.*` live. The parent supplies the physical checkpoint scope and
/// accounts for the rest of the decoder. This leaf ignores no checkpoint prefixes.
/// Quantization weight/bias shapes are `[24, 24, 1, 1, 1]`/`[24]`; embedding
/// weight/bias shapes are `[2048, 24]`/`[2048]`.
#[derive(DeviceSend)]
pub struct Folded<C: M = Chip, T = HbmTensor<bf16, C, Layout>, B = HbmTensor<f32, C, BiasLayout>> {
    pub weight: T,
    pub bias: B,
    pub shape: PhantomData<fn() -> C>,
}

impl<C: M, T, B> fmt::Debug for Folded<C, T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Folded").finish_non_exhaustive()
    }
}

/// Delegate the split-BF16 contraction and FP32 output to the public projection operation.
impl<'x, R: AxisName, C: M, T, B> Module<&'x HbmTensor<bf16, C, m![R, Parts]>> for Folded<C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, Layout>>,
    B: Borrow<HbmTensor<f32, C, BiasLayout>>,
{
    type Output = HbmTensor<f32, C, m![R, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, C, m![R, Parts]>,
    ) -> Self::Output {
        let weight: &HbmTensor<bf16, C, Layout> = self.weight.borrow();
        let bias: &HbmTensor<f32, C, BiasLayout> = self.bias.borrow();
        let projection: Unrounded<Parts, Hidden, C, _, _> =
            Unrounded(Affine::new(weight, bias), PhantomData);
        projection.forward(device, input)
    }
}

/// A composition can pass owned rows through the same borrowed execution path.
impl<R: AxisName, C: M, T, B> Module<HbmTensor<bf16, C, m![R, Parts]>> for Folded<C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, Layout>>,
    B: Borrow<HbmTensor<f32, C, BiasLayout>>,
{
    type Output = HbmTensor<f32, C, m![R, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensor<bf16, C, m![R, Parts]>,
    ) -> Self::Output {
        self.forward(device, &input)
    }
}

/// Folded coefficients in the public projection's output, input-part order.
pub type Layout = m![Hidden, Parts];

/// One FP32 bias for each decoder hidden feature.
pub type BiasLayout = m![Hidden];

// The video model re-exports these axes so its rows have the same nominal types.
axes![Parts = 128, Hidden = 2048];

/// Channel count of each video latent before post-quantization projection.
const CHANNELS: usize = 24;
