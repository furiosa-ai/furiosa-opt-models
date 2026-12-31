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
//!
//! The input projection is linear and the convolution after it zero-pads its input, so the two fold
//! into one convolution over the latent channels and a channel of ones that is zero on the padding
//! rows, which carries the projection's bias exactly at the edges too. Parameter loading decides
//! whether an input normalization is folded into the coefficients.
//!
//! The waveform convolution accumulates the products of BF16 coefficients and inputs in FP32 before
//! it clips to `[-1, 1]`. Each stereo channel retains its own contiguous span, including computed rows
//! past the live samples, and the caller supplies zeros in the input frame's padding rows.

use super::transformer::Chips;
use crate::Module;
use crate::functional::convolution;
use crate::functional::convolution::frames::{
    Blocked, Blocks, Doubled, Extent, Factor, Groups, Pads, Phase, Row, Scaled, Upsampled, Zero,
};
pub use crate::functional::convolution::frames::{Edge, FrameRows, Frames, LEAD, Span, Stereo};
use crate::functional::convolution::tiling::Strategy;
pub use crate::functional::convolution::transpose::Coefficients;
use crate::functional::convolution::transpose::{Bias, Half, INTEGER, Phased, Quad, Three, UpBand};
pub use crate::functional::convolution::{Band, Lag, Lane, Term};
use crate::functional::convolution::{
    DownBand, Produced, Reach, Split, conv1d, frames, interpolate, unfold,
};
use crate::functional::elementwise::add;
use crate::modules::convolution::Convolution;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{Columns, Fill};
use crate::primitives::hardware::ve::{Interleaved, Packets, cos_first};
use crate::primitives::order::Lanes as _;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Contract, Transport, ZipWith, contract, contramap, zip_with};
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::prelude::*;
use crate::tensor::scalar::Bf16In;
use crate::tensor::{Chip, alloc};
// The folded input's output axis must also name the first stage's input axis.
pub use input::{C1024, K7};
use std::borrow::Borrow;
use std::f32::consts::TAU;
use std::marker::PhantomData;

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
pub type Upsample<In, Out, const STRIDE: usize, C = Chips, X = Dram> = ConvolutionTranspose<
    Coefficients<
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
pub type Input<C = Chips> = Channels<LatentFrames, C>;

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

    use super::Lifted;
    use crate::Module;
    use crate::functional::convolution::frames::{Extent, Frames, Zero};
    use crate::functional::convolution::{Bias, Coefficients, Produced};
    use crate::modules::convolution::Convolution;
    use crate::tensor::memory::{Dram, Memory, Transfer};
    use crate::tensor::{Chip, Parameter, prelude::*, scalar::Bf16In};
    use core::borrow::Borrow;
    use core::fmt;
    use core::marker::PhantomData;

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
        D: Bf16In,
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
pub type LatentFrames = Span<208, 8, 207>;
pub type Fifth = Span<1040, 8, 1035>;
pub type TwentyFifth = Span<5200, 40, 5175>;
pub type Fiftieth = Span<10400, 80, 10350>;
pub type Hundredth = Span<20800, 104, 20700>;
pub type TwoHundredth = Span<41600, 200, 41400>;
pub type FourHundredth = Span<83200, 400, 82800>;
pub type Samples = Span<166400, 800, 165600>;

impl Scaled<Factor<5>> for LatentFrames {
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

// # BigVGAN

/// Input normalization and convolution, the `Stages` of upsampling, then the waveform head.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct BigVGAN<Normalization, Convolution, Stages, Waveform> {
    #[transfer(flatten)]
    pub normalization: Normalization,
    #[transfer(flatten)]
    pub convolution: Convolution,
    pub stages: Stages,
    pub waveform: Waveform,
}

impl<I, N, C, S, O, Normalization, Convolution, Stages, Waveform> Module<I>
    for BigVGAN<Normalization, Convolution, Stages, Waveform>
where
    Normalization: Module<I, Output = N>,
    Convolution: for<'n> Module<&'n N, Output = C>,
    Stages: for<'c> Module<&'c C, Output = S>,
    Waveform: for<'t> Module<&'t S, Output = O>,
{
    type Output = O;

    const TOPOLOGY: Topology = Normalization::TOPOLOGY;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.normalization.forward(&mut *device, input);
        let hidden = self.convolution.forward(&mut *device, &hidden);
        let hidden = self.stages.forward(&mut *device, &hidden);
        self.waveform.forward(device, &hidden)
    }
}

/// Upsampling feeds three residual stacks of different kernel widths, whose outputs are averaged.
#[derive(Clone, DeviceSend, Transfer)]
pub struct BigVganStage<Upsample, Narrow, Medium, Wide, Average> {
    pub upsample: Upsample,
    pub narrow: Narrow,
    pub medium: Medium,
    pub wide: Wide,
    pub average: Average,
}

impl<I, U, N, M, W, O, Upsample, Narrow, Medium, Wide, Average> Module<I>
    for BigVganStage<Upsample, Narrow, Medium, Wide, Average>
where
    Upsample: Module<I, Output = U>,
    Narrow: for<'u> Module<&'u U, Output = N>,
    Medium: for<'u> Module<&'u U, Output = M>,
    Wide: for<'u> Module<&'u U, Output = W>,
    Average: for<'a> Module<&'a (N, (M, W)), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let upsampled = self.upsample.forward(&mut *device, input);
        let narrow = self.narrow.forward(&mut *device, &upsampled);
        let medium = self.medium.forward(&mut *device, &upsampled);
        let wide = self.wide.forward(&mut *device, &upsampled);
        self.average.forward(device, &(narrow, (medium, wide)))
    }
}

/// Three residual units of one kernel width at rising dilation, each closed by an undilated
/// convolution: checkpoint `activations`, dilated `convs1` and undilated `convs2`, unit by unit.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct AmpBlock<Activation, First, Second, Third, Undilated, Add> {
    pub first: AmpUnit<Activation, First, Undilated, Add>,
    pub second: AmpUnit<Activation, Second, Undilated, Add>,
    pub third: AmpUnit<Activation, Third, Undilated, Add>,
}

impl<I, Y, Z, O, Activation, First, Second, Third, Undilated, Add> Module<I>
    for AmpBlock<Activation, First, Second, Third, Undilated, Add>
where
    AmpUnit<Activation, First, Undilated, Add>: Module<I, Output = Y>,
    AmpUnit<Activation, Second, Undilated, Add>: for<'y> Module<&'y Y, Output = Z>,
    AmpUnit<Activation, Third, Undilated, Add>: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.first.forward(&mut *device, input);
        let hidden = self.second.forward(&mut *device, &hidden);
        self.third.forward(device, &hidden)
    }
}

/// An activation and dilated convolution, then the next activation and an undilated convolution,
/// added to the input.
#[derive(Clone, DeviceSend, Transfer)]
pub struct AmpUnit<Activation, Dilated, Undilated, Add> {
    pub activation: Activation,
    pub dilated: Dilated,
    pub next: Activation,
    pub undilated: Undilated,
    pub add: Add,
}

impl<X, A1, D, A2, U, O, Activation, Dilated, Undilated, Add> Module<X>
    for AmpUnit<Activation, Dilated, Undilated, Add>
where
    Activation: for<'x> Module<&'x X, Output = A1> + for<'d> Module<&'d D, Output = A2>,
    Dilated: for<'a> Module<&'a A1, Output = D>,
    Undilated: for<'a> Module<&'a A2, Output = U>,
    Add: for<'x, 'u> Module<(&'x X, &'u U), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: X) -> O {
        let activated = self.activation.forward(&mut *device, &input);
        let hidden = self.dilated.forward(&mut *device, &activated);
        let activated = self.next.forward(&mut *device, &hidden);
        let branch = self.undilated.forward(&mut *device, &activated);
        self.add.forward(device, (&input, &branch))
    }
}

// # Periodic activation

/// Per-channel SnakeBeta parameters in the fixed-point forms its activation reads, each held as
/// `I` or `F`, owned or borrowed.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Snake<
    C: AxisName,
    X: M = Chip,
    I = HbmTensor<i32, X, m![C]>,
    F = HbmTensor<f32, X, m![C]>,
> {
    /// `alpha / pi` in Q1.30.
    pub periods: I,
    /// `1 / (2 (beta + 1e-9))` in Q10.21.
    pub offset: I,
    /// `-1 / (2 (beta + 1e-9))`.
    pub weight: F,
    pub shape: PhantomData<fn() -> (C, X)>,
}

/// `u + sin^2(alpha u) / (beta + 1e-9)` as `u + (1 - cos(2 pi frac(alpha u / pi))) / (2 beta)`,
/// a shift pair dropping the fixed-point period count's integer bits.
impl<'x, C: AxisName, S: Extent, X: M, I, F> Module<&'x Upsampled<i32, C, S, X>>
    for Snake<C, X, I, F>
where
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Upsampled<bf16, C, S, X>;

    fn forward(&self, device: &mut Device, fixed: &'x Upsampled<i32, C, S, X>) -> Self::Output {
        type Parameter<D, S, C, X> = DmTensor<D, X, m![Stereo], Blocks<S>, m![C]>;
        type Operand<D, S, C, X> = VrfTensor<D, X, m![Stereo], Blocks<S>, m![C]>;
        let periods: &HbmTensor<i32, X, m![C]> = self.periods.borrow();
        let offset: &HbmTensor<i32, X, m![C]> = self.offset.borrow();
        let weight: &HbmTensor<f32, X, m![C]> = self.weight.borrow();
        type Order<C> = Packets<m![C / 8], m![C % 8]>;
        let periods =
            contramap::<Parameter<i32, S, C, X>, { Transport::Tdma }, (), _>(device, periods);
        let periods = contramap::<Operand<i32, S, C, X>, { Transport::Direct(Tu::Sub) }, Order<C>, _>(
            &mut *device,
            periods.view(),
        );
        let offset =
            contramap::<Parameter<i32, S, C, X>, { Transport::Tdma }, (), _>(device, offset);
        let offset = contramap::<Operand<i32, S, C, X>, { Transport::Direct(Tu::Sub) }, Order<C>, _>(
            &mut *device,
            offset.view(),
        );
        let weight =
            contramap::<Parameter<f32, S, C, X>, { Transport::Tdma }, (), _>(device, weight);
        let weight = contramap::<Operand<f32, S, C, X>, { Transport::Direct(Tu::Sub) }, Order<C>, _>(
            &mut *device,
            weight.view(),
        );
        zip_with(
            device,
            ZipWith::<Self::Output, Interleave<m![{ Row<S> }, Phase, C / 8]>>::words(|copies| {
                let turns = copies
                    .mul_fixed(&periods, ())
                    .shl1(12, ())
                    .shr1(11, ())
                    .add((), &offset)
                    .from_fixed(INTEGER)
                    .fours()
                    .mul(TAU, ());
                cos_first(turns).mul1(&weight, ()).zip_add().eights()
            }),
            (fixed.view(), fixed.view()),
        )
    }
}

/// `down(snake(up(x)))` by two from checkpoint `upsample.filter`, `downsample.lowpass.filter` and
/// `act`: `input` repeats its edge samples over its padding rows, the result's are zero.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct AntiAliased<
    C: AxisName,
    X: M = Chip,
    U = UpBand<X>,
    D = DownBand<X>,
    I = HbmTensor<i32, X, m![C]>,
    F = HbmTensor<f32, X, m![C]>,
> {
    pub up: ConvolutionTranspose<U, (), 2>,
    pub snake: Snake<C, X, I, F>,
    pub down: Convolution<D, (), 2>,
}

impl<'x, D: Bf16In, C: AxisName, S: Scaled<Doubled>, X: M, U, B, I, F>
    Module<&'x Frames<D, C, S, X>> for AntiAliased<C, X, U, B, I, F>
where
    U: Borrow<UpBand<X>>,
    B: Borrow<DownBand<X>>,
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Frames<bf16, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<D, C, S, X>) -> Self::Output {
        const {
            assert!(
                S::Output::SIZE == 2 * S::SIZE
                    && S::Output::BLOCK == 2 * S::BLOCK
                    && S::Output::SAMPLES == 2 * S::SAMPLES
            )
        };
        let fixed = self.up.forward(&mut *device, input);
        let activated = self.snake.forward(&mut *device, &fixed);
        // SAFETY: two phases of a block's rows are the doubled span's rows of that block.
        let activated: Blocked<bf16, C, S::Output, X> = unsafe { activated.reshape() };
        let mut upsampled = alloc::<Frames<bf16, C, S::Output, X>>();
        <S::Output as Extent>::store(&mut *device, &activated, &mut upsampled);
        frames::Edge::fill(&mut *device, &mut upsampled, 2 * S::SAMPLES);
        let filtered = self
            .down
            .forward(&mut *device, (&upsampled, PhantomData::<S>));
        let mut output = alloc::<Frames<bf16, C, S, X>>();
        S::store(&mut *device, &filtered, &mut output);
        frames::Zero::fill(&mut *device, &mut output, S::SAMPLES);
        output
    }
}

/// Residual branches receive a reference to their input, which may already borrow its frame.
impl<'x, 'a, D: Bf16In, C: AxisName, S: Scaled<Doubled>, X: M, U, B, I, F>
    Module<&'x &'a Frames<D, C, S, X>> for AntiAliased<C, X, U, B, I, F>
where
    U: Borrow<UpBand<X>>,
    B: Borrow<DownBand<X>>,
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Frames<bf16, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x &'a Frames<D, C, S, X>) -> Self::Output {
        self.forward(device, *input)
    }
}

// # Transposed convolutions

/// torch's transposed convolution `y[o, t] = b[o] + sum_c sum_k w[c, o, k] x[c, (t + pad - k) /
/// STRIDE]` over `STRIDE`-divisible `t + pad - k`; padding rows hold what `P` reads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ConvolutionTranspose<W, B, const STRIDE: usize, P = ()> {
    pub weight: W,
    pub bias: B,
    pub pads: PhantomData<P>,
}

/// Three taps into every phase of every output channel in FP32, the phases then unfolded into
/// consecutive rows.
impl<'x, In, Out, const STRIDE: usize, S, U, P, X, T, B> Module<&'x Frames<f32, In, S, X>>
    for ConvolutionTranspose<Coefficients<In, Out, STRIDE, X, T>, B, STRIDE, P>
where
    In: AxisName,
    Out: AxisName,
    S: Scaled<Factor<STRIDE>, Output = U>,
    U: Extent,
    P: Pads,
    X: M,
    T: Borrow<HbmTensor<bf16, X, m![{ Symbol<Phased<Out, STRIDE>> }, Three, In]>>,
    B: Borrow<Bias<Out, STRIDE, X>>,
{
    type Output = Frames<f32, Out, U, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<f32, In, S, X>) -> Self::Output {
        const {
            assert!(matches!(
                Strategy::of(1, STRIDE * Out::SIZE, Three::SIZE, 1),
                Strategy::Dense
            ));
            assert!(U::SIZE == STRIDE * S::SIZE);
        };
        let phased = conv1d(
            &mut *device,
            (input, 1, self.weight.tensor(), self.bias.borrow()),
        );
        let mut output = alloc::<Frames<f32, Out, U, X>>();
        unfold(device, (&phased, &mut output));
        P::fill(device, &mut output, S::SAMPLES);
        output
    }
}

impl<'x, D: Bf16In, C: AxisName, S: Extent, X: M, U> Module<&'x Frames<D, C, S, X>>
    for ConvolutionTranspose<U, (), 2>
where
    U: Borrow<UpBand<X>>,
{
    type Output = frames::Upsampled<i32, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<D, C, S, X>) -> Self::Output {
        interpolate(device, (input, self.weight.borrow()))
    }
}

// # Latent rows

axes![Latent = 32, Halves = 2];

/// A latent's channels, a ones channel, then channels the folded coefficients weigh by zero.
#[derive(Clone, Debug)]
pub struct Lifted;

impl AxisName for Lifted {
    const NAME: Ident = Ident::new("Lifted");
    const SIZE: usize = 2 * Latent::SIZE;
}

/// A latent channel by channel, each channel's samples after the live ones ignored.
pub type Channels<S, X = Chip> = HbmTensor<f32, X, m![Stereo, Latent, { Symbol<S> }]>;

/// Each sample's channels as a row, `[z, 1, 1, 0, ...]` on every live one and zero on the padding.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Lift;

impl<'x, S: Extent, X: M> Module<&'x Channels<S, X>> for Lift {
    type Output = Frames<f32, Lifted, S, X>;

    // The rows' chip mapping decides how many chips a decoder that starts here runs on.
    const TOPOLOGY: Topology = Topology {
        chips: X::SIZE as u8,
        pes: 8,
    };

    fn forward(&self, device: &mut Device, latent: &'x Channels<S, X>) -> Self::Output {
        type Block<S, X, E> = DmTensor<f32, X, m![Stereo], frames::Blocks<S>, E>;
        let channels =
            contramap::<Block<S, X, m![Latent, { frames::Row<S> }]>, { Transport::Tdma }, (), _>(
                &mut *device,
                latent,
            );
        let mut rows = alloc::<Block<S, X, m![{ frames::Row<S> }, Latent]>>();
        contramap::<
            Block<S, X, m![{ frames::Row<S> }, Latent]>,
            { Transport::Te(Tu::Main) },
            Columns<f32, m![1], frames::Row<S>, m![Latent]>,
            _,
        >(&mut *device, (channels.view(), rows.view_mut()));
        let mut lifted = alloc::<Frames<f32, Lifted, S, X>>();
        let mut ones = contramap::<
            DmTensor<f32, X, m![1 # 2], m![1 # 256], m![Stereo, Latent]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(&mut *device, Fill::<0>);
        // A fill covers whole eight bytes; the second one is written on a zero coefficient.
        let first = ones
            .view_mut()
            .tile::<m![Latent], 2, m![Stereo, Latent = 2 #{!} Latent]>(0);
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            (Fill::<{ 1.0_f32.to_bits() }>, first),
        );
        {
            // SAFETY: a lifted row is its two halves in order; only that axis is split.
            let interior: HbmTensorViewMut<
                '_,
                f32,
                X,
                m![Stereo, { Symbol<S> } #{!} ({ frames::FrameRows<S> }), Halves, Latent],
            > = unsafe { S::interior(&mut lifted).reshape() };
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view(),
                    interior.tile::<m![Halves], 1, m![
                        Stereo,
                        { Symbol<S> } #{!} ({ frames::FrameRows<S> }),
                        Halves = 1 #{!} Halves,
                        Latent
                    ]>(0),
                ),
            );
        }
        {
            // SAFETY: a lifted row is its two halves in order; only that axis is split.
            let interior: HbmTensorViewMut<
                '_,
                f32,
                X,
                m![Stereo, { Symbol<S> } #{!} ({ frames::FrameRows<S> }), Halves, Latent],
            > = unsafe { S::interior(&mut lifted).reshape() };
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    ones.view(),
                    interior.tile::<m![Halves], 1, m![
                        Stereo,
                        { Symbol<S> } #{!} ({ frames::FrameRows<S> }),
                        Halves = 1 #{!} Halves,
                        Latent
                    ]>(1),
                ),
            );
        }
        frames::Zero::fill(&mut *device, &mut lifted, S::SAMPLES);
        lifted
    }
}

// # Waveform convolution

/// Seven taps into one channel, without bias, followed by a clamp to `[-1, 1]`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Waveform<C: AxisName, X: M = Chip, T = HbmTensor<bf16, X, m![Lane, Term, Lag, C]>> {
    /// Lane `l` weighs row `q` of the window pair by tap `q - l`.
    pub band: T,
    pub shape: PhantomData<fn() -> (C, X)>,
}

impl<C: AxisName, X: M, T> Waveform<C, X, T> {
    /// Retain a prepared band, owned or borrowed, without copying its storage.
    pub fn new(band: Band<C, X, T>) -> Self {
        Self {
            band: band.tensor,
            shape: PhantomData,
        }
    }
}

/// `clamp(sum_k sum_c w[k, c] x[t + k - 3, c], -1, 1)` for seven taps.
impl<'x, C: AxisName, S: Extent, X: M, T> Module<&'x Frames<bf16, C, S, X>> for Waveform<C, X, T>
where
    T: Borrow<HbmTensor<bf16, X, m![Lane, Term, Lag, C]>>,
{
    type Output = HbmTensor<f32, X, m![Stereo, { Symbol<S> }]>;

    fn forward(&self, device: &mut Device, input: &'x Frames<bf16, C, S, X>) -> Self::Output {
        const { assert!(C::SIZE > 0 && C::SIZE <= 16) };
        type Rows<C, S, X> =
            DmTensor<bf16, X, m![Stereo], Blocks<S>, m![{ Symbol<Groups<S>> }, Lag, C]>;
        // SAFETY: a group's eight lags are the block's consecutive rows; only the axes are renamed.
        let near: Rows<C, S, X> = unsafe { S::read(&mut *device, input, LEAD - 3).reshape() };
        let far: Rows<C, S, X> = unsafe { S::read(&mut *device, input, LEAD - 3 + 8).reshape() };
        let band = contramap::<
            DmTensor<bf16, X, m![Stereo], Blocks<S>, m![Lane, Term, Lag, C]>,
            { Transport::Tdma },
            (),
            _,
        >(device, self.band.borrow());
        let register: TrfTensor<bf16, X, m![Stereo], Blocks<S>, m![Lane], m![Term, Lag, C # 16]> =
            contramap::<
                TrfTensor<_, _, _, _, _, _>,
                { Transport::Direct(Tu::Sub) },
                Packets<m![Lane, Term, Lag], m![C # 16], m![C # 16], m![Lane, Term, Lag], m![C]>,
                _,
            >(device, band.view());
        let samples: DmTensor<f32, X, m![Stereo], Blocks<S>, m![{ Symbol<Groups<S>> }, Lane]> =
            contract(
                device,
                Contract::<
                    DmTensor<f32, _, _, _, _>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Interleaved<
                            Term,
                            Packets<
                                m![{ Symbol<Groups<S>> }, Term, Lag],
                                m![C # 16],
                                m![C # 16],
                                m![{ Symbol<Groups<S>> }, Term, Lag],
                                m![C],
                            >,
                        >,
                        Packets<m![{ Symbol<Groups<S>> }, Term, Lag], m![C # 16]>,
                        Packets<m![{ Symbol<Groups<S>> }], m![1]>,
                        Packets<m![{ Symbol<Groups<S>> }], m![Lane]>,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.plain().max(-1.0f32).min(1.0f32)
                }),
                ((near.view(), far.view()), &register, ()),
            );
        // SAFETY: a group's eight lanes are the block's consecutive rows; only the axes are renamed.
        let samples: DmTensor<f32, X, m![Stereo], Blocks<S>, m![{ Row<S> }]> =
            unsafe { samples.reshape() };
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &samples)
    }
}

// # Sums and means of frames

/// `x + y`: a residual update; the result's padding rows repeat its edge samples, for the
/// activation that follows.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Sum;

/// The average of three parallel blocks' outputs, its padding rows prepared for `P`'s kind of
/// consumer.
#[derive(Debug, Default, DeviceSend, Transfer)]
pub struct Mean<P = Zero>(pub PhantomData<P>);

impl<P> Clone for Mean<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> Copy for Mean<P> {}

/// `x + y` on every row of each block.
impl<C: AxisName, S: Extent, X: M> Module<(&Frames<f32, C, S, X>, &Frames<f32, C, S, X>, ())>
    for Sum
{
    type Output = Blocked<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y, ()): (&Frames<f32, C, S, X>, &Frames<f32, C, S, X>, ()),
    ) -> Blocked<f32, C, S, X> {
        let x = S::read(&mut *device, x, LEAD);
        let y = S::read(&mut *device, y, LEAD);
        self.forward(device, ((&x, &y), 1.0))
    }
}

impl<C: AxisName, S: Extent, X: M> Module<((&Blocked<f32, C, S, X>, &Blocked<f32, C, S, X>), f32)>
    for Sum
{
    type Output = Blocked<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        ((x, y), scale): ((&Blocked<f32, C, S, X>, &Blocked<f32, C, S, X>), f32),
    ) -> Self::Output {
        add(device, (x, y, scale))
    }
}

impl<'x, 'y, C: AxisName, S: Extent, X: M>
    Module<(&'x Frames<f32, C, S, X>, &'y Frames<f32, C, S, X>)> for Sum
{
    type Output = Frames<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (&'x Frames<f32, C, S, X>, &'y Frames<f32, C, S, X>),
    ) -> Self::Output {
        let rows = self.forward(&mut *device, (x, y, ()));
        let mut output = alloc::<Frames<f32, C, S, X>>();
        S::store(&mut *device, &rows, &mut output);
        Edge::fill(device, &mut output, S::SAMPLES);
        output
    }
}

/// A residual composition may lend an already borrowed input alongside its owned branch.
impl<'x, 'a, 'y, C: AxisName, S: Extent, X: M>
    Module<(&'x &'a Frames<f32, C, S, X>, &'y Frames<f32, C, S, X>)> for Sum
{
    type Output = Frames<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (&'x &'a Frames<f32, C, S, X>, &'y Frames<f32, C, S, X>),
    ) -> Self::Output {
        self.forward(device, (*x, y))
    }
}

impl<'x, C: AxisName, S: Extent, P: Pads, X: M>
    Module<&'x (
        Frames<f32, C, S, X>,
        (Frames<f32, C, S, X>, Frames<f32, C, S, X>),
    )> for Mean<P>
{
    type Output = Frames<f32, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        (a, (b, c)): &'x (
            Frames<f32, C, S, X>,
            (Frames<f32, C, S, X>, Frames<f32, C, S, X>),
        ),
    ) -> Self::Output {
        let rows = {
            let partial = Sum.forward(&mut *device, (a, b, ()));
            let c = S::read(&mut *device, c, LEAD);
            add(&mut *device, (&partial, &c, 1.0 / 3.0))
        };
        let mut output = alloc::<Frames<f32, C, S, X>>();
        S::store(&mut *device, &rows, &mut output);
        P::fill(device, &mut output, S::SAMPLES);
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::convolution::frames::{FrameRows, LEAD, Span};
    use furiosa_opt_std::runtime::launch;

    type Samples = Span<208, 8, 207>;

    #[device(chip = 1)]
    fn lift(device: &mut Device, latent: &Channels<Samples>) -> Frames<f32, Lifted, Samples> {
        Lift.forward(device, latent)
    }

    /// A live row holds its sample of every channel, then the ones; the `LEAD` rows on each side
    /// of the live ones are zero.
    #[tokio::test(flavor = "current_thread")]
    async fn lifts_channels_into_rows() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(lift.topology());
        let value = |at: usize| at as f32 + 0.5;
        let latent = HostTensor::<f32, m![Stereo, Latent, { Symbol<Samples> }]>::from_vec(
            (0..2 * 32 * 208).map(value),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let lifted = launch(lift, (&mut device, &latent))
            .await
            .unwrap()
            .to_host::<m![Stereo, { FrameRows<Samples> }, Lifted]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let rows = LEAD + 208 + LEAD;
        for (at, &got) in lifted.iter().enumerate() {
            let (side, row, lane) = (at / 64 / rows, at / 64 % rows, at % 64);
            // Rows past the padding are unspecified.
            if row >= LEAD + Samples::SAMPLES + LEAD {
                continue;
            }
            let expected = match (row.checked_sub(LEAD), lane) {
                (Some(sample @ 0..207), 0..32) => value((side * 32 + lane) * 208 + sample),
                (Some(0..207), 32 | 33) => 1.0,
                _ => 0.0,
            };
            assert_eq!(got, expected, "side {side}, row {row}, lane {lane}");
        }
    }
}
