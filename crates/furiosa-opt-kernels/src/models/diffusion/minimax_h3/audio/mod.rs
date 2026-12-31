//! H3's stereo audio decoder, composed from its BigVGAN modules and convolution leaves.
//!
//! Load relative to the audio component's physical checkpoint prefix. The folded input reads
//! `dec_in_proj.*` and `decoder.conv_pre.*`; stages and waveform read the named children of
//! `decoder`. No checkpoint prefix is ignored, and latent statistics do not transform decoder
//! inputs or parameters.
//!
//! Each activation retains both of its stored filters through the ordinary `AntiAliased` loader.
//! In the pinned checkpoint revision, all 254 stored activation
//! filters were checked and are bit-identical to `decoder.activation_post.upsample.filter`.
//! Each activation loads its own filters, retaining stored differences in other checkpoints.

use super::embeddings::Chips;
use crate::Module;
use crate::functional::convolution;
use crate::functional::convolution::frames::{Doubled, Factor, Phase, Scaled, Zero};
pub use crate::functional::convolution::frames::{Edge, FrameRows, Frames, LEAD, Span, Stereo};
use crate::functional::convolution::transpose::{Half, Phased, Quad, Three};
use crate::functional::convolution::{Produced, Reach, Split};
use crate::models::diffusion::minimax_h3::audio::latent::Lift;
use crate::models::diffusion::minimax_h3::audio::snake::AntiAliased;
use crate::models::diffusion::minimax_h3::audio::waveform::{Lag, Lane, Term, Waveform};
use crate::modules::convolution::Convolution;
use crate::tensor::memory::{Dram, Memory, Transfer};
pub use bigvgan::{AmpBlock, AmpUnit, BigVGAN, BigVganStage};
use furiosa_opt_std::prelude::*;
pub use input::{C1024, K7};
use residual::{Mean, Sum};
// The folded input's output axis must also name the first stage's input axis.

mod bigvgan;
pub mod latent;
mod residual;
pub mod snake;
pub mod transpose;
pub mod waveform;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/vae.py>
/// The upstream audio-decoder component contract, bound to the stereo latent geometry below.
/// Lifted stereo latents, the folded input convolution, seven stages, then clamped FP32 samples.
///
/// `X` selects the storage of every retained coefficient, bias, filter and SnakeBeta parameter;
/// `&X` borrows those same leaves. The default mapping replicates the decoder over the
/// deployment's four chips.
pub type Decoder<C = Chips, X = Dram> = BigVGAN<Lift, input::Input<C, X>, Stages<C, X>, Head<C, X>>;

/// The seven stages at widths 1024 → 512 → 256 → 128 → 64 → 32 → 16 → 8.
///
/// Only the final average repeats its edge samples, preparing the post activation; earlier averages
/// zero their padding rows.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Stages<C: M + 'static = Chips, X: Memory = Dram> {
    pub stage0: Stage<C1024, C512, 5, C, X>,
    pub stage1: Stage<C512, C256, 5, C, X>,
    pub stage2: Stage<C256, C128, 2, C, X>,
    pub stage3: Stage<C128, C64, 2, C, X>,
    pub stage4: Stage<C64, C32, 2, C, X>,
    pub stage5: Stage<C32, C16, 2, C, X>,
    pub stage6: Stage<C16, C8, 2, C, X, Edge>,
}

impl<I, Y0, Y1, Y2, Y3, Y4, Y5, O, C: M + 'static, X: Memory> Module<I> for Stages<C, X>
where
    Stage<C1024, C512, 5, C, X>: Module<I, Output = Y0>,
    Stage<C512, C256, 5, C, X>: for<'y> Module<&'y Y0, Output = Y1>,
    Stage<C256, C128, 2, C, X>: for<'y> Module<&'y Y1, Output = Y2>,
    Stage<C128, C64, 2, C, X>: for<'y> Module<&'y Y2, Output = Y3>,
    Stage<C64, C32, 2, C, X>: for<'y> Module<&'y Y3, Output = Y4>,
    Stage<C32, C16, 2, C, X>: for<'y> Module<&'y Y4, Output = Y5>,
    Stage<C16, C8, 2, C, X, Edge>: for<'y> Module<&'y Y5, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.stage0.forward(&mut *device, input);
        let hidden = self.stage1.forward(&mut *device, &hidden);
        let hidden = self.stage2.forward(&mut *device, &hidden);
        let hidden = self.stage3.forward(&mut *device, &hidden);
        let hidden = self.stage4.forward(&mut *device, &hidden);
        let hidden = self.stage5.forward(&mut *device, &hidden);
        self.stage6.forward(device, &hidden)
    }
}

/// An upsampling convolution, a residual stack of three blocks for each kernel width, then their
/// average.
pub type Stage<In, Out, const STRIDE: usize, C = Chips, X = Dram, P = Zero> = BigVganStage<
    Upsample<In, Out, STRIDE, C, X>,
    Block<Out, K3, C, X>,
    Block<Out, K7, C, X>,
    Block<Out, K11, C, X>,
    Mean<P>,
>;

/// Normalized transposed coefficients split into three-tap phases, with a bias per phase.
/// Input padding is zero; the upsampled frame repeats edge samples for the first activation.
pub type Upsample<In, Out, const STRIDE: usize, C = Chips, X = Dram> =
    transpose::ConvolutionTranspose<
        transpose::Coefficients<
            In,
            Out,
            STRIDE,
            C,
            <X as Memory>::Tensor<bf16, C, m![{ Symbol<Phased<Out, STRIDE>> }, Three, In]>,
        >,
        <X as Memory>::Tensor<f32, C, m![{ Symbol<Phased<Out, STRIDE>> }]>,
        STRIDE,
        Edge,
    >;

/// Three residual units of one kernel width, at dilations 1, 3 and 5.
pub type Block<Channels, Tap, C = Chips, X = Dram> = AmpBlock<
    Activation<Channels, C, X>,
    Dilated<Channels, Tap, 1, C, X>,
    Dilated<Channels, Tap, 3, C, X>,
    Dilated<Channels, Tap, 5, C, X>,
    Dilated<Channels, Tap, 1, C, X>,
    Sum,
>;

/// A residual unit of [`Block`].
pub type Unit<Channels, Tap, const DILATION: usize, C = Chips, X = Dram> = AmpUnit<
    Activation<Channels, C, X>,
    Dilated<Channels, Tap, DILATION, C, X>,
    Dilated<Channels, Tap, 1, C, X>,
    Sum,
>;

/// Dense normalized BF16 coefficients and FP32 bias; edge padding prepares the next activation.
pub type Dilated<Channels, Tap, const DILATION: usize, C = Chips, X = Dram> = Convolution<
    convolution::Coefficients<
        Channels,
        Channels,
        Tap,
        C,
        <X as Memory>::Tensor<bf16, C, m![{ Symbol<Produced<Channels>> }, Tap, Channels]>,
    >,
    <X as Memory>::Tensor<f32, C, m![{ Symbol<Produced<Channels>> }]>,
    1,
    DILATION,
    Edge,
>;

/// The stored up/down filters around SnakeBeta, with all four storage kinds selected by `X`.
/// The existing loader owns filter packing and the log-scale parameter conversion under `act`.
pub type Activation<Channels, C = Chips, X = Dram> = AntiAliased<
    Channels,
    C,
    <X as Memory>::Tensor<bf16, C, m![Quad, Phase, Half, Split, Term, Lag]>,
    <X as Memory>::Tensor<bf16, C, m![Lane, Split, Term, Reach]>,
    <X as Memory>::Tensor<i32, C, m![Channels]>,
    <X as Memory>::Tensor<f32, C, m![Channels]>,
>;

/// Post activation followed by the output waveform convolution.
#[derive(Debug, DeviceSend, Transfer)]
pub struct WaveformHead<Activation, Waveform> {
    pub activation_post: Activation,
    pub conv_post: Waveform,
}

impl<I, Y, O, Activation, Waveform> Module<I> for WaveformHead<Activation, Waveform>
where
    Activation: Module<I, Output = Y>,
    Waveform: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let activated = self.activation_post.forward(&mut *device, input);
        self.conv_post.forward(device, &activated)
    }
}

/// Post activation, then the bias-free seven-tap output convolution and waveform clamp.
pub type Head<C = Chips, X = Dram> = WaveformHead<
    Activation<C8, C, X>,
    Waveform<C8, C, <X as Memory>::Tensor<bf16, C, m![Lane, Term, Lag, C8]>>,
>;

/// Stereo latent channels, 207 live samples out of 208 allocated in each.
pub type Input<C = Chips> =
    crate::models::diffusion::minimax_h3::audio::latent::Channels<Latent, C>;

/// Stereo waveform, 165,600 live samples per channel in a 166,400-sample envelope.
/// Consumers trim each channel to `Samples::SAMPLES`, rather than concatenate padding as audio.
pub type Output<C = Chips> = HbmTensor<f32, C, m![Stereo, { Symbol<Samples> }]>;

pub mod input {
    //! H3's input projection folded into the audio decoder's first convolution.
    //!
    //! A 32-to-2048 projection feeds a 1024-output, seven-tap convolution. Weight normalization
    //! and projection folding run in FP64, then round through FP32 to BF16 in output, tap,
    //! lifted-input order. The projection bias weighs the lifted ones channel, which is zero on
    //! padding rows; the convolution bias remains FP32.
    //! No latent statistics transform is applied. The parent decoder supplies lifted rows and
    //! the physical audio checkpoint scope.

    use crate::Module;
    use crate::functional::convolution::frames::{Extent, Frames, Zero};
    use crate::functional::convolution::{Bias, Coefficients, Produced};
    use crate::models::diffusion::minimax_h3::audio::latent::Lifted;
    use crate::modules::convolution::Convolution;
    use crate::tensor::memory::{Dram, Memory, Transfer};
    use crate::tensor::{Chip, Parameter};
    use core::borrow::Borrow;
    use core::fmt;
    use core::marker::PhantomData;
    use furiosa_opt_std::prelude::*;

    /// The folded input convolution with both leaves in memory `X`, replicated on chips `C`.
    pub type Input<C = Chip, X = Dram> = Folded<
        C,
        <X as Memory>::Tensor<bf16, C, Layout>,
        <X as Memory>::Tensor<f32, C, BiasLayout>,
    >;

    /// A folded coefficient image and the unchanged first-convolution bias, owned or borrowed.
    ///
    /// Load relative to the audio component, where `dec_in_proj.*` and `decoder.conv_pre.*` live.
    /// The parent tree supplies that scope with a load rename; it must explicitly
    /// account for the other decoder weights. This leaf ignores no checkpoint prefixes.
    /// Projection weight/bias shapes are `[2048, 32, 1]`/`[2048]`; convolution magnitude,
    /// direction and bias shapes are `[1024, 1, 1]`, `[1024, 2048, 7]` and `[1024]`.
    #[derive(DeviceSend, Transfer)]
    #[transfer(manual)]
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
    impl<'x, D, S: Extent, C: M, T, B> Module<&'x Frames<D, Lifted, S, C>> for Folded<C, T, B>
    where
        D: MaterializableScalar + FetchCast<bf16>,
        T: Borrow<HbmTensor<bf16, C, Layout>>,
        B: Borrow<Bias<C1024, C>>,
    {
        type Output = Frames<f32, C1024, S, C>;

        fn forward(&self, device: &mut Device, input: &'x Frames<D, Lifted, S, C>) -> Self::Output {
            let convolution: Convolution<Coefficients<Lifted, C1024, K7, C, _>, _, 1, 1, Zero> =
                Convolution {
                    weight: Parameter::new(self.weight.tensor()),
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
}

/// Allocated rows, slice block sizes and live samples at each successive upsampling stage.
pub type Latent = Span<208, 8, 207>;
pub type Fifth = Span<1040, 8, 1035>;
pub type TwentyFifth = Span<5200, 40, 5175>;
pub type Fiftieth = Span<10400, 80, 10350>;
pub type Hundredth = Span<20800, 104, 20700>;
pub type TwoHundredth = Span<41600, 200, 41400>;
pub type FourHundredth = Span<83200, 400, 82800>;
pub type Samples = Span<166400, 800, 165600>;

impl Scaled<Factor<5>> for Latent {
    type Output = Fifth;
}
impl Scaled<Factor<5>> for Fifth {
    type Output = TwentyFifth;
}
impl Scaled<Factor<2>> for TwentyFifth {
    type Output = Fiftieth;
}
impl Scaled<Factor<2>> for Fiftieth {
    type Output = Hundredth;
}
impl Scaled<Factor<2>> for Hundredth {
    type Output = TwoHundredth;
}
impl Scaled<Factor<2>> for TwoHundredth {
    type Output = FourHundredth;
}
impl Scaled<Factor<2>> for FourHundredth {
    type Output = Samples;
}

impl Scaled<Doubled> for Fifth {
    type Output = Span<2080, 16, 2070>;
}
impl Scaled<Doubled> for TwentyFifth {
    type Output = Span<10400, 80, 10350>;
}
impl Scaled<Doubled> for Fiftieth {
    type Output = Span<20800, 160, 20700>;
}
impl Scaled<Doubled> for Hundredth {
    type Output = Span<41600, 208, 41400>;
}
impl Scaled<Doubled> for TwoHundredth {
    type Output = Span<83200, 400, 82800>;
}
impl Scaled<Doubled> for FourHundredth {
    type Output = Span<166400, 800, 165600>;
}
impl Scaled<Doubled> for Samples {
    type Output = Span<332800, 1600, 331200>;
}

axes![
    C512 = 512,
    C256 = 256,
    C128 = 128,
    C64 = 64,
    C32 = 32,
    C16 = 16,
    C8 = 8,
    K3 = 3,
    K11 = 11
];
