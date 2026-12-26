//! H3's input projection folded into the audio decoder's first convolution.
//!
//! A 32-to-2048 projection feeds a 1024-output, seven-tap convolution. Weight normalization
//! and projection folding run in FP64, then round through FP32 to BF16 in output, tap,
//! lifted-input order. The projection bias weighs the lifted ones channel, which is zero on
//! padding rows; the convolution bias remains FP32.
//! No latent statistics transform is applied. The parent decoder supplies lifted rows and
//! the physical audio checkpoint scope.

use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::convolution::frames::{Frames, Window, Zero};
use crate::ops::convolution::input::{Latent, Lifted};
use crate::ops::convolution::{self, Bias, Coefficients, Convolution, Produced};
use crate::tensor::Weight;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;

/// The folded input convolution with both leaves in memory `X`, replicated on chips `C`.
pub type Input<C = Chip, X = Hbm> =
    Folded<C, <X as Memory>::Tensor<bf16, C, Layout>, <X as Memory>::Tensor<f32, C, BiasLayout>>;

/// A folded coefficient image and the unchanged first-convolution bias, owned or borrowed.
///
/// Load relative to the audio component, where `dec_in_proj.*` and `decoder.conv_pre.*` live.
/// The parent tree supplies that scope with `Named` or a load rename; it must explicitly
/// account for the other decoder weights. This leaf ignores no checkpoint prefixes.
/// Projection weight/bias shapes are `[2048, 32, 1]`/`[2048]`; convolution magnitude,
/// direction and bias shapes are `[1024, 1, 1]`, `[1024, 2048, 7]` and `[1024]`.
#[derive(DeviceSend)]
pub struct Folded<C: M = Chip, T = HbmTensor<bf16, C, Layout>, B = Bias<C1024, C>> {
    pub weight: Coefficients<Lifted, C1024, K7, C, T>,
    pub bias: B,
}

impl<C: M, T, B> fmt::Debug for Folded<C, T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Folded").finish_non_exhaustive()
    }
}

/// Reuse the public dense convolution, including its FP32 accumulation and zero output pads.
impl<'x, D, S: Window, C: M, T, B> Module<&'x Frames<D, Lifted, S, C>> for Folded<C, T, B>
where
    D: MaterializableScalar + FetchCast<bf16>,
    T: Borrow<HbmTensor<bf16, C, Layout>>,
    B: Borrow<Bias<C1024, C>>,
{
    type Output = Frames<f32, C1024, S, C>;

    fn forward(&self, device: &mut Device, input: &'x Frames<D, Lifted, S, C>) -> Self::Output {
        let convolution: Convolution<Coefficients<Lifted, C1024, K7, C, _>, _, 1, 1, Zero> =
            Convolution {
                weight: Weight::new(self.weight.tensor()),
                bias: self.bias.borrow(),
                pads: PhantomData,
            };
        convolution.forward(device, input)
    }
}

/// Coefficients in the public dense convolution's output, tap, lifted-input order.
pub type Layout = m![{ Symbol<Produced<C1024>> }, K7, Lifted];

/// One FP32 bias for each dense output channel.
pub type BiasLayout = m![{ Symbol<Produced<C1024>> }];

axes![C1024 = 1024, K7 = 7];

/// Width of the input projection and first convolution's shared intermediate channels.
const PROJECTED: usize = 2048;
