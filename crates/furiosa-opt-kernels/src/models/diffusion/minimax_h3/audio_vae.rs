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
    Blocked, Blocks, Groups, Interior, Phase, Row, Upsampled,
};
pub use crate::functional::convolution::frames::{FrameRows, Frames, LEAD, Span, Stereo};
pub use crate::functional::convolution::transpose::Coefficients;
use crate::functional::convolution::transpose::{Bias, Half, INTEGER, Phased, Quad, Three, UpBand};
pub use crate::functional::convolution::{Band, Lag, Lane, Term};
use crate::functional::convolution::{
    DownBand, Produced, Reach, Split, conv_transpose1d, interpolate,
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
    pub stage0: Stage0<C, X>,
    pub stage1: Stage1<C, X>,
    pub stage2: Stage2<C, X>,
    pub stage3: Stage3<C, X>,
    pub stage4: Stage4<C, X>,
    pub stage5: Stage5<C, X>,
    pub stage6: Stage6<C, X>,
}

impl<I, Y0, Y1, Y2, Y3, Y4, Y5, O, C: M + 'static, X: Memory> Module<I> for Stages<C, X>
where
    Stage0<C, X>: Module<I, Output = Y0>,
    Stage1<C, X>: for<'y> Module<&'y Y0, Output = Y1>,
    Stage2<C, X>: for<'y> Module<&'y Y1, Output = Y2>,
    Stage3<C, X>: for<'y> Module<&'y Y2, Output = Y3>,
    Stage4<C, X>: for<'y> Module<&'y Y3, Output = Y4>,
    Stage5<C, X>: for<'y> Module<&'y Y4, Output = Y5>,
    Stage6<C, X>: for<'y> Module<&'y Y5, Output = O>,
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

/// An upsampling convolution into the span `S`, a residual stack of three blocks for each kernel
/// width, whose activations run over the span `Wide` of twice the rows, then their average.
pub type Stage<
    In,
    Out,
    const STRIDE: usize,
    S,
    Wide,
    C = Chips,
    X = Dram,
    const REPLICATE: bool = false,
> = BigVganStage<
    Upsample<In, Out, STRIDE, S, C, X>,
    Block<Out, Taps<3>, Wide, C, X>,
    Block<Out, Taps<7>, Wide, C, X>,
    Block<Out, Taps<11>, Wide, C, X>,
    Mean<REPLICATE>,
>;

/// The stages in order, each with the span it computes and that span at twice its rate.
pub type Stage0<C, X> = Stage<Channels<1024>, Channels<512>, 5, Fifth, Span<2080, 16, 2070>, C, X>;
pub type Stage1<C, X> =
    Stage<Channels<512>, Channels<256>, 5, TwentyFifth, Span<10400, 80, 10350>, C, X>;
pub type Stage2<C, X> =
    Stage<Channels<256>, Channels<128>, 2, Fiftieth, Span<20800, 160, 20700>, C, X>;
pub type Stage3<C, X> =
    Stage<Channels<128>, Channels<64>, 2, Hundredth, Span<41600, 208, 41400>, C, X>;
pub type Stage4<C, X> =
    Stage<Channels<64>, Channels<32>, 2, TwoHundredth, Span<83200, 400, 82800>, C, X>;
pub type Stage5<C, X> =
    Stage<Channels<32>, Channels<16>, 2, FourHundredth, Span<166400, 800, 165600>, C, X>;
pub type Stage6<C, X> = Stage<Channels<16>, Channels<8>, 2, Samples, TwiceSamples, C, X, true>;

/// Normalized transposed coefficients split into three-tap phases, with a bias per phase.
/// Input padding is zero; the upsampled frame repeats edge samples for the first activation.
pub type Upsample<In, Out, const STRIDE: usize, S, C = Chips, X = Dram> = ConvolutionTranspose<
    Coefficients<
        In,
        Out,
        STRIDE,
        C,
        <X as Memory>::Tensor<bf16, C, m![{ Symbol<Phased<Out, STRIDE>> }, Three, In]>,
    >,
    <X as Memory>::Tensor<f32, C, m![{ Symbol<Phased<Out, STRIDE>> }]>,
    STRIDE,
    S,
>;

/// Three residual units of one kernel width, at dilations 1, 3 and 5.
pub type Block<Width, Tap, Wide, C = Chips, X = Dram> = AmpBlock<
    Activation<Width, Wide, C, X>,
    Dilated<Width, Tap, 1, C, X>,
    Dilated<Width, Tap, 3, C, X>,
    Dilated<Width, Tap, 5, C, X>,
    Dilated<Width, Tap, 1, C, X>,
    Sum,
>;

/// A residual unit of [`Block`].
pub type Unit<Width, Tap, const DILATION: usize, Wide, C = Chips, X = Dram> = AmpUnit<
    Activation<Width, Wide, C, X>,
    Dilated<Width, Tap, DILATION, C, X>,
    Dilated<Width, Tap, 1, C, X>,
    Sum,
>;

/// Dense normalized BF16 coefficients and FP32 bias; edge padding prepares the next activation.
pub type Dilated<Width, Tap, const DILATION: usize, C = Chips, X = Dram> = Convolution<
    convolution::Coefficients<
        Width,
        Width,
        Tap,
        C,
        <X as Memory>::Tensor<bf16, C, m![{ Symbol<Produced<Width>> }, Tap, Width]>,
    >,
    <X as Memory>::Tensor<f32, C, m![{ Symbol<Produced<Width>> }]>,
    1,
    DILATION,
>;

/// The stored up/down filters around SnakeBeta, with all four storage kinds selected by `X`.
/// The existing loader owns filter packing and the log-scale parameter conversion under `act`.
pub type Activation<Width, Wide, C = Chips, X = Dram> = AntiAliased<
    Width,
    Wide,
    C,
    <X as Memory>::Tensor<bf16, C, m![Quad, Phase, Half, Split, Term, Lag]>,
    <X as Memory>::Tensor<bf16, C, m![Lane, Split, Term, Reach]>,
    <X as Memory>::Tensor<i32, C, m![Width]>,
    <X as Memory>::Tensor<f32, C, m![Width]>,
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
    Activation<Channels<8>, TwiceSamples, C, X>,
    Waveform<
        Channels<8>,
        C,
        <X as Memory>::Tensor<bf16, C, m![Lane, Term, Lag, { Symbol<Channels<8>> }]>,
    >,
>;

/// Stereo latent channels, 207 live samples out of 208 allocated in each.
pub type Input<C = Chips> = Latents<LatentFrames, C>;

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

    use super::{Channels, Lifted, Taps};
    use crate::Module;
    use crate::functional::convolution::frames::{Frames, Span};
    use crate::functional::convolution::{Bias, Coefficients, Produced, conv1d};
    use crate::tensor::memory::{Dram, Memory, Transfer};
    use crate::tensor::{Chip, prelude::*, scalar::Bf16In, view};
    use core::borrow::Borrow;
    use core::fmt;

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
    pub struct Folded<C: M = Chip, T = HbmTensor<bf16, C, Layout>, B = Bias<Channels<1024>, C>> {
        pub weight: Coefficients<Lifted, Channels<1024>, Taps<7>, C, T>,
        pub bias: B,
    }

    impl<C: M, T, B> fmt::Debug for Folded<C, T, B> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("Folded").finish_non_exhaustive()
        }
    }

    /// The dense convolution, accumulated in FP32, with zeros in the result's padding rows.
    impl<'x, D, const ROWS: usize, const BLOCK: usize, const LIVE: usize, C: M, T, B>
        Module<&'x Frames<D, Lifted, Span<ROWS, BLOCK, LIVE>, C>> for Folded<C, T, B>
    where
        D: Bf16In,
        T: Borrow<HbmTensor<bf16, C, Layout>>,
        B: Borrow<Bias<Channels<1024>, C>>,
    {
        type Output = Frames<f32, Channels<1024>, Span<ROWS, BLOCK, LIVE>, C>;

        fn forward(
            &self,
            device: &mut Device,
            input: &'x Frames<D, Lifted, Span<ROWS, BLOCK, LIVE>, C>,
        ) -> Self::Output {
            let output = conv1d(
                &mut *device,
                (input, 1, self.weight.tensor(), self.bias.borrow()),
            );
            let mut output: Self::Output = view::relabel(output);
            Span::zero(device, &mut output);
            output
        }
    }

    /// Coefficients in the public dense convolution's output, tap, lifted-input order.
    pub type Layout = m![{ Symbol<Produced<Channels<1024>>> }, { Symbol<Taps<7>> }, Lifted];

    /// One FP32 bias for each dense output channel.
    pub type BiasLayout = m![{ Symbol<Produced<Channels<1024>>> }];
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
/// The waveform's span at twice its rate, where the last activations run.
pub type TwiceSamples = Span<332800, 1600, 331200>;

/// The features of a convolution's input. Its output is [`Produced`] or [`Phased`], so that one
/// mapping never holds two axes of this name.
#[derive(Clone, Debug)]
pub struct Channels<const N: usize>;

impl<const N: usize> AxisName for Channels<N> {
    const NAME: Ident = Ident::new("Channels");
    const SIZE: usize = N;
}

/// The taps of a convolution's kernel.
#[derive(Clone, Debug)]
pub struct Taps<const N: usize>;

impl<const N: usize> AxisName for Taps<N> {
    const NAME: Ident = Ident::new("Taps");
    const SIZE: usize = N;
}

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
impl<'x, C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M, I, F>
    Module<&'x Upsampled<i32, C, Span<ROWS, BLOCK, LIVE>, X>> for Snake<C, X, I, F>
where
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Upsampled<bf16, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        fixed: &'x Upsampled<i32, C, Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
        type Parameter<D, S, C, X> = DmTensor<D, X, m![Stereo], Blocks<S>, m![C]>;
        type Operand<D, S, C, X> = VrfTensor<D, X, m![Stereo], Blocks<S>, m![C]>;
        let periods: &HbmTensor<i32, X, m![C]> = self.periods.borrow();
        let offset: &HbmTensor<i32, X, m![C]> = self.offset.borrow();
        let weight: &HbmTensor<f32, X, m![C]> = self.weight.borrow();
        type Order<C> = Packets<m![C / 8], m![C % 8]>;
        type Samples<S, C> = m![{ Row<S> }, Phase, C / 8];
        let periods =
            contramap::<Parameter<i32, Span<ROWS, BLOCK, LIVE>, C, X>, { Transport::Tdma }, (), _>(
                device, periods,
            );
        let periods = contramap::<
            Operand<i32, Span<ROWS, BLOCK, LIVE>, C, X>,
            { Transport::Direct(Tu::Sub) },
            Order<C>,
            _,
        >(&mut *device, periods.view());
        let offset =
            contramap::<Parameter<i32, Span<ROWS, BLOCK, LIVE>, C, X>, { Transport::Tdma }, (), _>(
                device, offset,
            );
        let offset = contramap::<
            Operand<i32, Span<ROWS, BLOCK, LIVE>, C, X>,
            { Transport::Direct(Tu::Sub) },
            Order<C>,
            _,
        >(&mut *device, offset.view());
        let weight =
            contramap::<Parameter<f32, Span<ROWS, BLOCK, LIVE>, C, X>, { Transport::Tdma }, (), _>(
                device, weight,
            );
        let weight = contramap::<
            Operand<f32, Span<ROWS, BLOCK, LIVE>, C, X>,
            { Transport::Direct(Tu::Sub) },
            Order<C>,
            _,
        >(&mut *device, weight.view());
        zip_with(
            device,
            ZipWith::<Self::Output, Interleave<Samples<Span<ROWS, BLOCK, LIVE>, C>>>::words(
                |copies| {
                    let turns = copies
                        .mul_fixed(&periods, ())
                        .shl1(12, ())
                        .shr1(11, ())
                        .add((), &offset)
                        .from_fixed(INTEGER)
                        .fours()
                        .mul(TAU, ());
                    cos_first(turns).mul1(&weight, ()).zip_add().eights()
                },
            ),
            (fixed.view(), fixed.view()),
        )
    }
}

/// `down(snake(up(x)))` by two from checkpoint `upsample.filter`, `downsample.lowpass.filter` and
/// `act`: `input` repeats its edge samples over its padding rows, the result's are zero. `Wide` is
/// the span of the signal at twice its rate.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct AntiAliased<
    C: AxisName,
    Wide: AxisName,
    X: M = Chip,
    U = UpBand<X>,
    D = DownBand<X>,
    I = HbmTensor<i32, X, m![C]>,
    F = HbmTensor<f32, X, m![C]>,
> {
    pub up: ConvolutionTranspose<U, (), 2, Wide>,
    pub snake: Snake<C, X, I, F>,
    pub down: Convolution<D, (), 2>,
}

impl<
    'x,
    D: Bf16In,
    C: AxisName,
    const ROWS: usize,
    const BLOCK: usize,
    const LIVE: usize,
    const WIDE_ROWS: usize,
    const WIDE_BLOCK: usize,
    const WIDE_LIVE: usize,
    X: M,
    U,
    B,
    I,
    F,
> Module<&'x Frames<D, C, Span<ROWS, BLOCK, LIVE>, X>>
    for AntiAliased<C, Span<WIDE_ROWS, WIDE_BLOCK, WIDE_LIVE>, X, U, B, I, F>
where
    U: Borrow<UpBand<X>>,
    B: Borrow<DownBand<X>>,
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Frames<bf16, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Frames<D, C, Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
        const { assert!(WIDE_ROWS == 2 * ROWS && WIDE_BLOCK == 2 * BLOCK && WIDE_LIVE == 2 * LIVE) };
        let fixed = self.up.forward(&mut *device, input);
        let activated = self.snake.forward(&mut *device, &fixed);
        // SAFETY: two phases of a block's rows are the doubled span's rows of that block.
        let activated: Blocked<bf16, C, Span<WIDE_ROWS, WIDE_BLOCK, WIDE_LIVE>, X> =
            unsafe { activated.reshape() };
        let mut upsampled = alloc::<Frames<bf16, C, Span<WIDE_ROWS, WIDE_BLOCK, WIDE_LIVE>, X>>();
        Span::store(&mut *device, &activated, &mut upsampled);
        Span::replicate(&mut *device, &mut upsampled);
        let filtered = self.down.forward(
            &mut *device,
            (&upsampled, PhantomData::<Span<ROWS, BLOCK, LIVE>>),
        );
        let mut output = alloc::<Frames<bf16, C, Span<ROWS, BLOCK, LIVE>, X>>();
        Span::store(&mut *device, &filtered, &mut output);
        Span::zero(&mut *device, &mut output);
        output
    }
}

/// Residual branches receive a reference to their input, which may already borrow its frame.
impl<
    'x,
    'a,
    D: Bf16In,
    C: AxisName,
    const ROWS: usize,
    const BLOCK: usize,
    const LIVE: usize,
    Wide: AxisName,
    X: M,
    U,
    B,
    I,
    F,
> Module<&'x &'a Frames<D, C, Span<ROWS, BLOCK, LIVE>, X>> for AntiAliased<C, Wide, X, U, B, I, F>
where
    Self: for<'f> Module<
            &'f Frames<D, C, Span<ROWS, BLOCK, LIVE>, X>,
            Output = Frames<bf16, C, Span<ROWS, BLOCK, LIVE>, X>,
        >,
{
    type Output = Frames<bf16, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x &'a Frames<D, C, Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
        self.forward(device, *input)
    }
}

// # Transposed convolutions

/// torch's transposed convolution `y[o, t] = b[o] + sum_c sum_k w[c, o, k] x[c, (t + pad - k) /
/// STRIDE]` over `STRIDE`-divisible `t + pad - k`, whose samples `t` are the span `S`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ConvolutionTranspose<W, B, const STRIDE: usize, S: AxisName> {
    pub weight: W,
    pub bias: B,
    pub samples: PhantomData<S>,
}

/// Three taps into every phase of every output channel in FP32, the phases then unfolded into
/// consecutive rows; the padding rows repeat an edge sample, for the activation that follows.
impl<
    'x,
    In,
    Out,
    const STRIDE: usize,
    const ROWS: usize,
    const BLOCK: usize,
    const LIVE: usize,
    const OUT_ROWS: usize,
    const OUT_BLOCK: usize,
    const OUT_LIVE: usize,
    X,
    T,
    B,
> Module<&'x Frames<f32, In, Span<ROWS, BLOCK, LIVE>, X>>
    for ConvolutionTranspose<
        Coefficients<In, Out, STRIDE, X, T>,
        B,
        STRIDE,
        Span<OUT_ROWS, OUT_BLOCK, OUT_LIVE>,
    >
where
    In: AxisName,
    Out: AxisName,
    X: M,
    T: Borrow<HbmTensor<bf16, X, m![{ Symbol<Phased<Out, STRIDE>> }, Three, In]>>,
    B: Borrow<Bias<Out, STRIDE, X>>,
{
    type Output = Frames<f32, Out, Span<OUT_ROWS, OUT_BLOCK, OUT_LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Frames<f32, In, Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
        let mut output: Self::Output = conv_transpose1d(
            &mut *device,
            (input, self.weight.tensor(), self.bias.borrow()),
        );
        Span::replicate(device, &mut output);
        output
    }
}

impl<
    'x,
    D: Bf16In,
    C: AxisName,
    const ROWS: usize,
    const BLOCK: usize,
    const LIVE: usize,
    Wide: AxisName,
    X: M,
    U,
> Module<&'x Frames<D, C, Span<ROWS, BLOCK, LIVE>, X>> for ConvolutionTranspose<U, (), 2, Wide>
where
    U: Borrow<UpBand<X>>,
{
    type Output = Upsampled<i32, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Frames<D, C, Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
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
pub type Latents<S, X = Chip> = HbmTensor<f32, X, m![Stereo, Latent, { Symbol<S> }]>;

/// Each sample's channels as a row, `[z, 1, 1, 0, ...]` on every live one and zero on the padding.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Lift;

impl<'x, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M>
    Module<&'x Latents<Span<ROWS, BLOCK, LIVE>, X>> for Lift
{
    type Output = Frames<f32, Lifted, Span<ROWS, BLOCK, LIVE>, X>;

    // The rows' chip mapping decides how many chips a decoder that starts here runs on.
    const TOPOLOGY: Topology = Topology {
        chips: X::SIZE as u8,
        pes: 8,
    };

    fn forward(
        &self,
        device: &mut Device,
        latent: &'x Latents<Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
        type Block<S, X, E> = DmTensor<f32, X, m![Stereo], Blocks<S>, E>;
        let channels = contramap::<
            Block<Span<ROWS, BLOCK, LIVE>, X, m![Latent, { Row<Span<ROWS, BLOCK, LIVE>> }]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, latent);
        let mut rows = alloc::<
            Block<Span<ROWS, BLOCK, LIVE>, X, m![{ Row<Span<ROWS, BLOCK, LIVE>> }, Latent]>,
        >();
        contramap::<
            Block<Span<ROWS, BLOCK, LIVE>, X, m![{ Row<Span<ROWS, BLOCK, LIVE>> }, Latent]>,
            { Transport::Te(Tu::Main) },
            Columns<f32, m![1], Row<Span<ROWS, BLOCK, LIVE>>, m![Latent]>,
            _,
        >(&mut *device, (channels.view(), rows.view_mut()));
        let mut lifted = alloc::<Frames<f32, Lifted, Span<ROWS, BLOCK, LIVE>, X>>();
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
                m![Stereo, { Interior<Span<ROWS, BLOCK, LIVE>> }, Halves, Latent],
            > = unsafe { Span::interior(&mut lifted).reshape() };
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    rows.view(),
                    interior.tile::<m![Halves], 1, m![
                        Stereo,
                        { Interior<Span<ROWS, BLOCK, LIVE>> },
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
                m![Stereo, { Interior<Span<ROWS, BLOCK, LIVE>> }, Halves, Latent],
            > = unsafe { Span::interior(&mut lifted).reshape() };
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    ones.view(),
                    interior.tile::<m![Halves], 1, m![
                        Stereo,
                        { Interior<Span<ROWS, BLOCK, LIVE>> },
                        Halves = 1 #{!} Halves,
                        Latent
                    ]>(1),
                ),
            );
        }
        Span::zero(&mut *device, &mut lifted);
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
impl<'x, C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M, T>
    Module<&'x Frames<bf16, C, Span<ROWS, BLOCK, LIVE>, X>> for Waveform<C, X, T>
where
    T: Borrow<HbmTensor<bf16, X, m![Lane, Term, Lag, C]>>,
{
    type Output = HbmTensor<f32, X, m![Stereo, { Symbol<Span<ROWS, BLOCK, LIVE>> }]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Frames<bf16, C, Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
        const { assert!(C::SIZE > 0 && C::SIZE <= 16) };
        type Rows<C, S, X> =
            DmTensor<bf16, X, m![Stereo], Blocks<S>, m![{ Symbol<Groups<S>> }, Lag, C]>;
        // SAFETY: a group's eight lags are the block's consecutive rows; only the axes are renamed.
        let near: Rows<C, Span<ROWS, BLOCK, LIVE>, X> =
            unsafe { Span::read(&mut *device, input, LEAD - 3).reshape() };
        let far: Rows<C, Span<ROWS, BLOCK, LIVE>, X> =
            unsafe { Span::read(&mut *device, input, LEAD - 3 + 8).reshape() };
        let band = contramap::<
            DmTensor<bf16, X, m![Stereo], Blocks<Span<ROWS, BLOCK, LIVE>>, m![Lane, Term, Lag, C]>,
            { Transport::Tdma },
            (),
            _,
        >(device, self.band.borrow());
        let register: TrfTensor<
            bf16,
            X,
            m![Stereo],
            Blocks<Span<ROWS, BLOCK, LIVE>>,
            m![Lane],
            m![Term, Lag, C # 16],
        > = contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Lane, Term, Lag], m![C # 16], m![C # 16], m![Lane, Term, Lag], m![C]>,
            _,
        >(device, band.view());
        let samples: DmTensor<
            f32,
            X,
            m![Stereo],
            Blocks<Span<ROWS, BLOCK, LIVE>>,
            m![{ Symbol<Groups<Span<ROWS, BLOCK, LIVE>>> }, Lane],
        > = contract(
            device,
            Contract::<
                DmTensor<f32, _, _, _, _>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Interleaved<
                        Term,
                        Packets<
                            m![{ Symbol<Groups<Span<ROWS, BLOCK, LIVE>>> }, Term, Lag],
                            m![C # 16],
                            m![C # 16],
                            m![{ Symbol<Groups<Span<ROWS, BLOCK, LIVE>>> }, Term, Lag],
                            m![C],
                        >,
                    >,
                    Packets<m![{ Symbol<Groups<Span<ROWS, BLOCK, LIVE>>> }, Term, Lag], m![C # 16]>,
                    Packets<m![{ Symbol<Groups<Span<ROWS, BLOCK, LIVE>>> }], m![1]>,
                    Packets<m![{ Symbol<Groups<Span<ROWS, BLOCK, LIVE>>> }], m![Lane]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain().max(-1.0f32).min(1.0f32)
            }),
            ((near.view(), far.view()), &register, ()),
        );
        // SAFETY: a group's eight lanes are the block's consecutive rows; only the axes are renamed.
        let samples: DmTensor<
            f32,
            X,
            m![Stereo],
            Blocks<Span<ROWS, BLOCK, LIVE>>,
            m![{ Row<Span<ROWS, BLOCK, LIVE>> }],
        > = unsafe { samples.reshape() };
        contramap::<Self::Output, { Transport::Tdma }, (), _>(device, &samples)
    }
}

// # Sums and means of frames

/// `x + y`: a residual update; the result's padding rows repeat its edge samples, for the
/// activation that follows.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Sum;

/// The average of three parallel blocks' outputs; the result's padding rows are zeros, for a
/// convolution, or with `REPLICATE` repeat its edge samples, for an activation.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Mean<const REPLICATE: bool = false>;

/// `x + y` on every row of each block.
impl<C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M>
    Module<(
        &Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        &Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        (),
    )> for Sum
{
    type Output = Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y, ()): (
            &Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            &Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            (),
        ),
    ) -> Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X> {
        let x = Span::read(&mut *device, x, LEAD);
        let y = Span::read(&mut *device, y, LEAD);
        self.forward(device, ((&x, &y), 1.0))
    }
}

impl<C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M>
    Module<(
        (
            &Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            &Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        ),
        f32,
    )> for Sum
{
    type Output = Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        ((x, y), scale): (
            (
                &Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
                &Blocked<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            ),
            f32,
        ),
    ) -> Self::Output {
        add(device, (x, y, scale))
    }
}

impl<'x, 'y, C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M>
    Module<(
        &'x Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        &'y Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
    )> for Sum
{
    type Output = Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (
            &'x Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            &'y Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        ),
    ) -> Self::Output {
        let rows = self.forward(&mut *device, (x, y, ()));
        let mut output = alloc::<Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>>();
        Span::store(&mut *device, &rows, &mut output);
        Span::replicate(device, &mut output);
        output
    }
}

/// A residual composition may lend an already borrowed input alongside its owned branch.
impl<'x, 'a, 'y, C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M>
    Module<(
        &'x &'a Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        &'y Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
    )> for Sum
{
    type Output = Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        (x, y): (
            &'x &'a Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            &'y Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        ),
    ) -> Self::Output {
        self.forward(device, (*x, y))
    }
}

impl<
    'x,
    C: AxisName,
    const ROWS: usize,
    const BLOCK: usize,
    const LIVE: usize,
    const REPLICATE: bool,
    X: M,
>
    Module<&'x (
        Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        (
            Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
        ),
    )> for Mean<REPLICATE>
{
    type Output = Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        (a, (b, c)): &'x (
            Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            (
                Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
                Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>,
            ),
        ),
    ) -> Self::Output {
        let rows = {
            let partial = Sum.forward(&mut *device, (a, b, ()));
            let c = Span::read(&mut *device, c, LEAD);
            add(&mut *device, (&partial, &c, 1.0 / 3.0))
        };
        let mut output = alloc::<Frames<f32, C, Span<ROWS, BLOCK, LIVE>, X>>();
        Span::store(&mut *device, &rows, &mut output);
        if REPLICATE {
            Span::replicate(device, &mut output);
        } else {
            Span::zero(device, &mut output);
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::convolution::frames::{FrameRows, LEAD, Span};
    use crate::tensor::Parameter;
    use furiosa_opt_std::runtime::launch;

    type DoubledSamples = Span<416, 8, 414>;
    type Samples = Span<208, 8, 207>;

    #[device(chip = 1)]
    fn lift(device: &mut Device, latent: &Latents<Samples>) -> Frames<f32, Lifted, Samples> {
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

    #[device(chip = 1)]
    fn upsample(
        device: &mut Device,
        input: &Frames<f32, Channels<8>, Samples>,
        weight: &HbmTensor<
            bf16,
            Chip,
            m![{ Symbol<Phased<Channels<8>, 2>> }, Three, { Symbol<Channels<8>> }],
        >,
        bias: &Bias<Channels<8>, 2, Chip>,
    ) -> Frames<f32, Channels<8>, DoubledSamples> {
        ConvolutionTranspose::<
            Coefficients<Channels<8>, Channels<8>, 2, Chip, _>,
            _,
            2,
            DoubledSamples,
        > {
            weight: Parameter::new(weight),
            bias,
            samples: PhantomData,
        }
        .forward(device, input)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn upsample_pads_around_output_live_samples() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(upsample.topology());
        let (in_rows, out_rows, ch) = (LEAD + 208 + LEAD, LEAD + 416 + LEAD, Channels::<8>::SIZE);
        let mut input_vec = vec![0.0f32; 2 * in_rows * ch];
        for side in 0..2 {
            for s in 0..Samples::SAMPLES {
                for c in 0..ch {
                    input_vec[(side * in_rows + LEAD + s) * ch + c] =
                        (s + 1) as f32 + (side * 16 + c) as f32 * 0.25;
                }
            }
        }
        let mut weight_vec = vec![bf16::from_f32(0.0); 2 * ch * 3 * ch];
        for phase in 0..2 {
            for o in 0..ch {
                weight_vec[((phase * ch + o) * 3 + 1) * ch + o] = bf16::from_f32(1.0);
            }
        }
        let mut bias_vec = vec![0.0f32; 2 * ch];
        for phase in 0..2 {
            for o in 0..ch {
                bias_vec[phase * ch + o] = (phase * 512) as f32;
            }
        }
        let input =
            HostTensor::<f32, m![Stereo, { FrameRows<Samples> }, { Symbol<Channels<8>> }]>::from_vec(input_vec)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let weight = HostTensor::<
            bf16,
            m![{ Symbol<Phased<Channels<8>, 2>> }, Three, { Symbol<Channels<8>> }],
        >::from_vec(weight_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let bias = HostTensor::<f32, m![{ Symbol<Phased<Channels<8>, 2>> }]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(upsample, (&mut device, &input, &weight, &bias))
            .await
            .unwrap()
            .to_host::<m![Stereo, { FrameRows<DoubledSamples> }, { Symbol<Channels<8>> }]>(
                &mut device.pdma,
            )
            .await
            .unwrap()
            .into_vec();
        let expected_sample = |side: usize, t: usize, c: usize| {
            let (s, phase) = (t / 2, t % 2);
            bf16::from_f32((s + 1) as f32 + (side * 16 + c) as f32 * 0.25).to_f32()
                + (phase * 512) as f32
        };
        for side in 0..2 {
            for row in 0..LEAD + DoubledSamples::SAMPLES + LEAD {
                let t = row.saturating_sub(LEAD).min(DoubledSamples::SAMPLES - 1);
                for c in 0..ch {
                    let got = output[(side * out_rows + row) * ch + c];
                    let want = expected_sample(side, t, c);
                    assert_eq!(got, want, "side {side}, row {row}, ch {c}");
                }
            }
        }
    }
}
