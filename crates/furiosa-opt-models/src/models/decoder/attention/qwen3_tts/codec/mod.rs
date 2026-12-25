//! Qwen3-TTS's speech decoder on the device, `Qwen3TTSTokenizerV2Decoder` of the 12 Hz speech
//! tokenizer in the checkpoint's `speech_tokenizer` folder: a launch's codec frames through the
//! [`front`] into latent rows, then past the transformer into 24 kHz samples, as projections of
//! windows of time-major rows.
//!
//! - A signal is HBM rows, one a sample's channels. A launch holds [`FRAMES`] codec frames, the
//!   live ones first; its rows past a call's live frames are computed and read by no caller, as
//!   every layer is causal.
//! - A causal convolution of `K` taps `D` samples apart is `K` projections, tap `k` of the rows
//!   `(K - 1 - k) D` before each output: windows of one framed buffer, whose [`LEAD`] rows before
//!   the signal stay zero.
//! - A transposed convolution of stride `S` and `2S` taps is two projections of a row into the `S`
//!   phases of the output channels, of the row itself and of the row before; a row's phases are the
//!   output's consecutive samples, so the sum read as rows of the output channels is the output.
//!   The upsamplers' convolutions of `S` taps take the first projection alone.
//! - Channels widen to a projection's tiling with zeros, 192 to 256 and 96 to 128; SnakeBeta and
//!   every projection keep the added ones zero.
//! - The last convolution writes [`BLOCK`] consecutive samples a row, projecting the block of as
//!   many input rows and the block before, so the waveform comes out contiguous.

use core::f64::consts::PI;

use furiosa_opt_std::prelude::*;

use serde::Deserialize;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::models::config::{self, Literal};
use crate::models::{Class, Implements};
use crate::ops::linear::Affine;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::clamp::Clamp;
use crate::ops::pointwise::snake::{FusedSnake, Periodic};
use crate::tensor::axis;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;
use crate::{Module, Op};

pub use causal::{
    Block1SnakeTransposePe4, CausalConv, CausalConv2Full, CausalConv7, CausalConv7Full,
    CausalDense1, CausalDense1Gelu2x, CausalDense1Parts, CausalDense1Residual, CausalDense1SwiGlu,
    CausalLaunch, CausalLaunch7, CausalResidualLaunch, CausalSnakeLaunch2Full,
    CausalSnakeLaunch2Split, CausalSnakeLaunch7, CausalSnakeLaunch7Full, CausalSnakeResidualLaunch,
    ClusterOf, FramedAxis, OutputConv7, OutputSnakeConv7Clamp, PackedWeight,
};
pub use front::{
    Front, PreTransformer, PreTransformer2x32Pe4, PreTransformer2x64, PreTransformer2x64Pe4,
    PreTransformer4x32, PreTransformer4x32Pe4, PreTransformer32Pe4, PreTransformer64PackedPe4,
    PreTransformerPacked, PreTransformerPackedPe4, PreTransformerPe4, QuantizeLaunch,
    QuantizeLaunch32Pe4, QuantizeLaunch64Pe4, QuantizeLaunchPe4, SlidingAttention,
    SlidingAttentionPe4,
};

pub mod causal;
pub mod encoder;
pub mod front;

axes![
    Latent = 1024,
    Phases = 2048,
    Expanded = 4096,
    First = 1536,
    Second = 768,
    Third = 384,
    Fourth = 192,
    Fifth = 96,
    Phased1 = 6144,
    Phased2 = 1920,
    Phased3 = 768,
    Phased4 = 288,
    Window = 12288,
    Samples = 128,
    LatentOut = 1024,
    FirstOut = 1536,
    SecondOut = 768,
    ThirdOut = 384,
    FourthOut = 192,
    FifthOut = 96,
    Tap1 = 1,
    Tap2 = 2,
    Tap3 = 3,
    Tap7 = 7,
    LatentGroups128 = 128,
    Tile16 = 16,
    Tile24 = 24,
    Tile32 = 32,
    Tile40 = 40,
    Tile64 = 64,
    Tile80 = 80,
    Tile96 = 96,
    Tile128 = 128,
    Tile160 = 160,
    Tile192 = 192,
    Tile256 = 256,
    Tile480 = 480,
    Tile512 = 512,
    Tile640 = 640,
    Tile960 = 960,
    Tile1024 = 1024,
    Tile1280 = 1280,
    Tile2048 = 2048,
    Tile2560 = 2560,
    Tile3840 = 3840,
    Tile5120 = 5120,
    Tile7680 = 7680,
    Tile10240 = 10240,
    Tile11520 = 11520,
    Tile15360 = 15360,
    Tile30720 = 30720
];

crate::impl_framed_slice!(
    Tile16 => 16,
    Tile24 => 24,
    Tile32 => 32,
    Tile40 => 40,
    Tile64 => 64,
    Tile80 => 80,
    Tile96 => 96,
    Tile128 => 128,
    Tile160 => 160,
    Tile192 => 192,
    Tile256 => 256,
    Tile480 => 480,
    Tile512 => 512,
    Tile640 => 640,
    Tile960 => 960,
    Tile1024 => 1024,
    Tile1280 => 1280,
    Tile2048 => 2048,
    Tile2560 => 2560,
    Tile3840 => 3840,
    Tile5120 => 5120,
    Tile7680 => 7680,
    Tile10240 => 10240,
    Tile11520 => 11520,
    Tile15360 => 15360,
    Tile30720 => 30720,
);

/// A channel axis and its twin of the same size, which a projection of the channels into
/// themselves writes, as a weight's two axes must differ.
pub trait Twin: AxisName {
    type Out: AxisName;
}

impl Twin for Latent {
    type Out = LatentOut;
}

impl Twin for Second {
    type Out = SecondOut;
}

impl Twin for Third {
    type Out = ThirdOut;
}

impl Twin for Fourth {
    type Out = FourthOut;
}

impl Twin for Fifth {
    type Out = FifthOut;
}

/// Codec frames a front launch holds: 10.24 s at 12.5 Hz (128f), 5.12 s for 1x64/2x32 (64f),
/// or 2.56 s for small solo chunks (32f).
pub const FRAMES: usize = 128;
pub const FRAMES64: usize = 64;
pub const FRAMES32: usize = 32;

/// Codec frames a waveform launch holds: 4 exact causal halo frames plus output frames (`SPAN6`,
/// `SPAN8`, `SPAN16`, `SPAN24`, `SPAN`, `SPAN48`, `SPAN64`, `SPAN80`, `SPAN96`).
pub const SPAN6: usize = 6;
pub const SPAN8: usize = 8;
pub const SPAN16: usize = 16;
pub const SPAN24: usize = 24;
pub const SPAN: usize = 32;
pub const SPAN48: usize = 48;
pub const SPAN64: usize = 64;
pub const SPAN80: usize = 80;
pub const SPAN96: usize = 96;

/// Codec frames a 16-frame, 32-frame, 64-frame, or 80-frame upsample/convolve launch holds (12
/// causal halo + up to 4, 20, 52, or 68 output).
pub const UP_SPAN16: usize = 16;
pub const UP_SPAN32: usize = 32;
pub const UP_SPAN: usize = 64;
pub const UP_SPAN80: usize = 80;
pub const HALO_UP: usize = 12;

/// Minimum leading codec frames required for exact causal waveform receptive field (3.5 frames).
pub const HALO: usize = 4;

/// Samples a codec frame decodes into: 24 kHz over 12.5 Hz.
pub const SAMPLES: usize = 1920;

/// Rows before a framed buffer's signal that stay zero: divisible by 16 (max `First / Fifth`
/// ratio for packed SnakeBeta) and at least the largest tiled causal halo (`80` rows for `d = 9`
/// on `RW = 80` slices).
pub const LEAD: usize = 80;

/// Samples a row of the last convolution's output holds, and the rows of its input it projects
/// together.
pub const BLOCK: usize = 128;

/// Taps of every causal convolution but the residual units' second and the projections.
pub const TAPS: usize = 7;

/// The sample distances of a block's residual units' taps.
pub const DILATIONS: [usize; 3] = [1, 3, 9];

/// A front launch's rows: its frames, then each upsampler's (full 128-frame, 80-frame, and 64-frame).
pub type Frames = axis::Rows<128>;
pub type Twice = axis::Rows<256>;
pub type Latents = axis::Rows<512>;
pub type Frames80 = axis::Rows<80>;
pub type Twice80 = axis::Rows<160>;
pub type Latents80 = axis::Rows<320>;
pub type Frames64 = axis::Rows<64>;
pub type Twice64 = axis::Rows<128>;
pub type Latents64 = axis::Rows<256>;
pub type Frames32 = axis::Rows<32>;
pub type Twice32 = axis::Rows<64>;
pub type Frames16 = axis::Rows<16>;
pub type Twice16 = axis::Rows<32>;

/// A 6-frame waveform launch's rows (4 halo + up to 2 output frames, or ctx=0 + up to 6 frames).
pub type Latents6 = axis::Rows<24>;
pub type Rows1_6 = axis::Rows<192>;
pub type Rows2_6 = axis::Rows<960>;
pub type Rows3_6 = axis::Rows<3840>;
pub type Rows4_6 = axis::Rows<11520>;

/// An 8-frame waveform launch's rows (4 halo + up to 4 output frames, or ctx=0 + up to 8 frames).
pub type Latents8 = axis::Rows<32>;
pub type Rows1_8 = axis::Rows<256>;
pub type Rows2_8 = axis::Rows<1280>;
pub type Rows3_8 = axis::Rows<5120>;
pub type Rows4_8 = axis::Rows<15360>;

/// A 24-frame waveform launch's rows (e.g. 4x(4+1..2) packed quad, 3x(4+4) triple, or 2x(4+8) pair).
pub type Latents24 = axis::Rows<96>;
pub type Rows1_24 = axis::Rows<768>;
pub type Rows2_24 = axis::Rows<3840>;
pub type Rows3_24 = axis::Rows<15360>;
pub type Rows4_24 = axis::Rows<46080>;

/// A 32-frame waveform launch's rows: sliced latents, then each block's output rows and their
/// 1536-wide SnakeBeta/Add views.
pub type Latents32 = axis::Rows<128>;
pub type Rows1 = axis::Rows<1024>;
pub type Rows2 = axis::Rows<5120>;
pub type Rows3 = axis::Rows<20480>;
pub type Rows4 = axis::Rows<61440>;
pub type Packed1 = axis::Rows<512>;
pub type Packed2 = axis::Rows<1280>;
pub type Packed3 = axis::Rows<2560>;
pub type Packed4 = axis::Rows<3840>;

/// A 16-frame waveform launch's rows (4 halo + up to 12 output frames).
pub type Latents16 = axis::Rows<64>;
pub type Rows1_16 = axis::Rows<512>;
pub type Rows2_16 = axis::Rows<2560>;
pub type Rows3_16 = axis::Rows<10240>;
pub type Rows4_16 = axis::Rows<30720>;
pub type Packed1_16 = axis::Rows<256>;
pub type Packed2_16 = axis::Rows<640>;
pub type Packed3_16 = axis::Rows<1280>;
pub type Packed4_16 = axis::Rows<1920>;
pub type Blocks16 = axis::Rows<256>;

/// The last convolution's output rows, [`BLOCK`] samples each: a 32-frame launch's 480 live blocks
/// and 32 zero-padded tail blocks to give whole blocks of 256 rows.
pub type Blocks = axis::Rows<512>;

/// A 48-frame waveform launch's rows (closes the 32->64 cliff for 4x8=48f and 2x16=40f).
pub type Latents48 = axis::Rows<192>;
pub type Rows1_48 = axis::Rows<1536>;
pub type Rows2_48 = axis::Rows<7680>;
pub type Rows3_48 = axis::Rows<30720>;
pub type Rows4_48 = axis::Rows<92160>;

/// A 64-frame (2x32 batched) waveform launch's rows and packed SnakeBeta views.
pub type Rows1_64 = axis::Rows<2048>;
pub type Rows2_64 = axis::Rows<10240>;
pub type Rows3_64 = axis::Rows<40960>;
pub type Rows4_64 = axis::Rows<122880>;
pub type Packed1_64 = axis::Rows<1024>;
pub type Packed2_64 = axis::Rows<2560>;
pub type Packed3_64 = axis::Rows<5120>;
pub type Packed4_64 = axis::Rows<7680>;
pub type Blocks64 = axis::Rows<1024>;

/// An 80-frame waveform launch's rows (single-launch throughput clips new=61..76 or 2x36 pairs).
pub type Rows1_80 = axis::Rows<2560>;
pub type Rows2_80 = axis::Rows<12800>;
pub type Rows3_80 = axis::Rows<51200>;
pub type Rows4_80 = axis::Rows<153600>;

/// A 96-frame waveform launch's rows (single-launch throughput clips new=77..92 or 2x40..44 pairs).
pub type Latents96 = axis::Rows<384>;
pub type Rows1_96 = axis::Rows<3072>;
pub type Rows2_96 = axis::Rows<15360>;
pub type Rows3_96 = axis::Rows<61440>;
pub type Rows4_96 = axis::Rows<184320>;

/// BF16 coefficients over `In` with an FP32 bias of `Out`.
pub type Biased<In, Out> =
    Affine<HbmTensor<bf16, Chip, m![Out, In]>, HbmTensor<f32, Chip, m![Out]>>;

/// SnakeBeta's periodic term over `W` channels, which a caller adds to its input.
pub type Snake<W> = Periodic<W, Chip>;

/// A causal convolution's taps, the first holding the bias.
pub type Taps<In, Out> = [Biased<In, Out>; TAPS];

/// A causal convolution's taps as one launch: each tap's projection of its window of a framed
/// signal, the windows in tap order, summed.
#[derive(DeviceSend)]
pub struct Convolution<'t, In: AxisName, Out: AxisName, const N: usize>(
    pub &'t [Biased<In, Out>; N],
);

impl<X, In: AxisName, Out: AxisName, const N: usize> !Op<X> for Convolution<'_, In, Out, N> {}

impl<'x, R: AxisName, In: AxisName, Out: AxisName, const N: usize, E>
    Module<&'x [HbmTensor<bf16, Chip, m![R, In]>; N], E, &mut ()> for Convolution<'_, In, Out, N>
{
    type Output = HbmTensor<bf16, Chip, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        windows: &'x [HbmTensor<bf16, Chip, m![R, In]>; N],
    ) -> Self::Output {
        const {
            assert!(N > 0, "a convolution must have at least one tap");
        }
        let mut sum = HbmTensor::new();
        #[unroll]
        for tap in 0..N {
            let projected = Op::forward(&self.0[tap], &mut *device, &windows[tap]);
            sum = match tap {
                0 => projected,
                _ => Op::forward(&Add, &mut *device, (&sum, &projected)),
            };
        }
        sum
    }
}

/// SnakeBeta as one launch: the input plus its periodic term.
#[derive(DeviceSend)]
pub struct SnakeBeta<'t, W: AxisName>(pub &'t Snake<W>);

impl<X, W: AxisName> !Op<X> for SnakeBeta<'_, W> {}

impl<'x, R: AxisName, W: AxisName, E> Module<&'x HbmTensor<bf16, Chip, m![R, W]>, E, &mut ()>
    for SnakeBeta<'_, W>
{
    type Output = HbmTensor<bf16, Chip, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![R, W]>,
    ) -> Self::Output {
        Op::forward(&FusedSnake(self.0), &mut *device, x)
    }
}

const CONVNEXT_LN_EPS: f32 = 1e-6;

/// `Qwen3TTSTokenizerV2ConvNeXtBlock`: a depthwise causal convolution of seven taps, DM-resident
/// LayerNorm, fused `pwconv1 + 2*GELU`, and fused `pwconv2(0.5*gamma) + residual`.
#[derive(DeviceSend)]
pub struct ConvNeXt {
    /// Depthwise 7-tap weights (`[Latent]` per tap) and FP32 bias (`[Latent]`).
    pub dw_weight: [HbmTensor<bf16, Chip, m![Latent]>; TAPS],
    pub dw_bias: HbmTensor<f32, Chip, m![Latent]>,
    pub norm_weight: HbmTensor<bf16, Chip, m![Latent]>,
    pub norm_bias: HbmTensor<bf16, Chip, m![Latent]>,
    pub pwconv1: CausalConv<Latent, Expanded, Tap1>,
    /// `0.5 * gamma` times the checkpoint's weight (paired with `CausalDense1Gelu2x`), `gamma` times bias.
    pub pwconv2: CausalConv<Expanded, Latent, Tap1>,
}

/// Half of `R` (rows per cluster).
#[derive(Clone, Debug)]
pub struct HalfRows<R>(core::marker::PhantomData<R>);
impl<R: AxisName> AxisName for HalfRows<R> {
    const NAME: Ident = Ident::new("HalfRows");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(4));
        R::SIZE / 2
    };
}

/// Quarter of `R` (rows per slice).
#[derive(Clone, Debug)]
pub struct QuarterRows<R>(core::marker::PhantomData<R>);
impl<R: AxisName> AxisName for QuarterRows<R> {
    const NAME: Ident = Ident::new("QuarterRows");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(4));
        R::SIZE / 4
    };
}

/// Sequential waves of `CL * HalfRows<R>` rows (`1` on 8-PE `CL = 2`, `2` on 4-PE `CL = 1`).
#[derive(Clone, Debug)]
pub struct DwWaves<const CL: usize>;
impl<const CL: usize> AxisName for DwWaves<CL> {
    const NAME: Ident = Ident::new("DwWaves");
    const SIZE: usize = {
        assert!(CL == 1 || CL == 2);
        2 / CL
    };
}

type DwCl<const CL: usize> = m![{ Symbol<ClusterOf<CL>> }];
type DwWaveAxis<const CL: usize> = Symbol<DwWaves<CL>>;
type DwSlices<R> = m![[{ Symbol<HalfRows<R>> } / ({ Symbol<QuarterRows<R>> }), Latent / 8] # 256];
type DwStatSlices<R> =
    m![[{ Symbol<HalfRows<R>> } / ({ Symbol<QuarterRows<R>> }), LatentGroups128] # 256];
type DwRows<R> = m![{ Symbol<HalfRows<R>> } % ({ Symbol<QuarterRows<R>> })];

/// Fused elementwise 7-tap depthwise causal convolution + exact FP32 DM-resident `LayerNorm`
/// (`eps = 1e-6`) over `[R, Latent]` (`R` multiple of 4) across `CL` clusters (`2` for 8-PE, `1`
/// for 4-PE) and all 256 slices. Keeps the depthwise output in FP32 DM through mean/var/standardize
/// (zero HBM roundtrip and zero replicated weight/epsilon DMA stalls).
#[derive(DeviceSend)]
pub struct DepthwiseConv7Norm<'a, const CL: usize = 2> {
    pub weight: &'a [HbmTensor<bf16, Chip, m![Latent]>; TAPS],
    pub bias: &'a HbmTensor<f32, Chip, m![Latent]>,
    pub norm_weight: &'a HbmTensor<bf16, Chip, m![Latent]>,
    pub norm_bias: &'a HbmTensor<bf16, Chip, m![Latent]>,
}

impl<'x, R: AxisName, const CL: usize> Op<&'x [HbmTensor<bf16, Chip, m![R, Latent]>; TAPS]>
    for DepthwiseConv7Norm<'_, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        windows: &'x [HbmTensor<bf16, Chip, m![R, Latent]>; TAPS],
    ) -> Self::Output {
        const {
            assert!(R::SIZE == DwWaves::<CL>::SIZE * CL * HalfRows::<R>::SIZE);
        }

        let bias_dm: DmTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![Latent % 8]> =
            self.bias.to_dm(&mut device.tdma);
        let bias_vrf: VrfTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![Latent % 8]> = device
            .sub
            .begin(bias_dm.view())
            .fetch::<m![1], m![Latent % 8]>()
            .collect::<m![1], m![Latent % 8]>()
            .to_vrf();
        drop(bias_dm);

        let ln_w_dm: DmTensor<bf16, Chip, DwCl<CL>, DwSlices<R>, m![Latent % 8]> =
            self.norm_weight.to_dm(&mut device.tdma);
        let ln_w_vrf: VrfTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![Latent % 8]> = device
            .sub
            .begin(ln_w_dm.view())
            .fetch::<m![1], m![Latent % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![1], m![Latent % 8]>()
            .to_vrf();
        drop(ln_w_dm);

        let ln_b_dm: DmTensor<bf16, Chip, DwCl<CL>, DwSlices<R>, m![Latent % 8]> =
            self.norm_bias.to_dm(&mut device.tdma);
        let ln_b_vrf: VrfTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![Latent % 8]> = device
            .sub
            .begin(ln_b_dm.view())
            .fetch::<m![1], m![Latent % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![1], m![Latent % 8]>()
            .to_vrf();
        drop(ln_b_dm);

        let mut out_hbm: HbmTensor<
            bf16,
            Chip,
            m![{ DwWaveAxis<CL> }, { Symbol<ClusterOf<CL>> }, { Symbol<HalfRows<R>> }, Latent],
        > = HbmTensor::new();

        for wave in 0..DwWaves::<CL>::SIZE {
            let mut acc: DmTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![{ DwRows<R> }, Latent % 8]> =
                DmTensor::new();
            #[unroll]
            for tap in 0..TAPS {
                let w_dm: DmTensor<bf16, Chip, DwCl<CL>, DwSlices<R>, m![Latent % 8]> =
                    self.weight[tap].to_dm(&mut device.tdma);
                let w_vrf: VrfTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![Latent % 8]> = device
                    .sub
                    .begin(w_dm.view())
                    .fetch::<m![1], m![Latent % 8]>()
                    .fetch_cast::<f32>()
                    .collect::<m![1], m![Latent % 8]>()
                    .to_vrf();
                // SAFETY: `R == DwWaves * CL * HalfRows`.
                let win_view: HbmTensorView<
                    '_,
                    bf16,
                    Chip,
                    m![
                        { DwWaveAxis<CL> },
                        { Symbol<ClusterOf<CL>> },
                        { Symbol<HalfRows<R>> },
                        Latent
                    ],
                > = unsafe { windows[tap].view().reshape() };
                let win_dm: DmTensor<
                    bf16,
                    Chip,
                    DwCl<CL>,
                    DwSlices<R>,
                    m![{ DwRows<R> }, Latent % 8],
                > = win_view
                    .tile::<m![{ DwWaveAxis<CL> }], 1, m![
                        { DwWaveAxis<CL> } = 1 # ({ DwWaveAxis<CL> }),
                        { Symbol<ClusterOf<CL>> },
                        { Symbol<HalfRows<R>> },
                        Latent
                    ]>(wave)
                    .to_dm(&mut device.tdma);
                acc = if tap == 0 {
                    device
                        .main
                        .begin(win_dm.view())
                        .fetch::<DwRows<R>, m![Latent % 8]>()
                        .fetch_cast::<f32>()
                        .collect::<DwRows<R>, m![Latent % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                        .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
                        .vector_widen_concat::<DwRows<R>, m![Latent % 8]>()
                        .vector_final()
                        .commit_trim::<m![Latent % 8]>()
                        .commit()
                } else {
                    let prev_vrf: VrfTensor<
                        f32,
                        Chip,
                        DwCl<CL>,
                        DwSlices<R>,
                        m![{ DwRows<R> }, Latent % 8],
                    > = device
                        .sub
                        .begin(acc.view())
                        .fetch::<DwRows<R>, m![Latent % 8]>()
                        .collect::<DwRows<R>, m![Latent % 8]>()
                        .to_vrf();
                    device
                        .main
                        .begin(win_dm.view())
                        .fetch::<DwRows<R>, m![Latent % 8]>()
                        .fetch_cast::<f32>()
                        .collect::<DwRows<R>, m![Latent % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                        .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
                        .vector_widen_concat::<DwRows<R>, m![Latent % 8]>()
                        .vector_final()
                        .commit_trim::<m![Latent % 8]>()
                        .commit()
                };
            }

            // In-DM LayerNorm over `Latent = 1024` across the 128 feature slices per row group.
            let mean_stat: DmTensor<
                f32,
                Chip,
                DwCl<CL>,
                DwStatSlices<R>,
                m![{ DwRows<R> }, 1 # 8],
            > = device
                .main
                .begin(acc.view())
                .fetch::<DwRows<R>, m![Latent % 8]>()
                .collect::<DwRows<R>, m![Latent % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                .vector_intra_slice_reduce::<Latent, DwRows<R>, m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div(const { Latent::SIZE as f32 })
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<DwStatSlices<R>, DwRows<R>>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // SAFETY: every feature slice of a row holds the identical all-reduced row mean.
            let mean_dm: DmTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
                unsafe { mean_stat.reshape() };
            let mean_vrf: VrfTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
                device
                    .sub
                    .begin(mean_dm.view())
                    .fetch::<DwRows<R>, m![1 # 8]>()
                    .collect::<DwRows<R>, m![1 # 8]>()
                    .to_vrf();

            let centered: DmTensor<
                f32,
                Chip,
                DwCl<CL>,
                DwSlices<R>,
                m![{ DwRows<R> }, Latent % 8],
            > = device
                .main
                .begin(acc.view())
                .fetch::<DwRows<R>, m![Latent % 8]>()
                .collect::<DwRows<R>, m![Latent % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
                .vector_widen_concat::<DwRows<R>, m![Latent % 8]>()
                .vector_final()
                .commit_trim::<m![Latent % 8]>()
                .commit();
            drop(mean_vrf);
            drop(mean_dm);
            drop(acc);

            let var_stat: DmTensor<f32, Chip, DwCl<CL>, DwStatSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
                device
                    .main
                    .begin(centered.view())
                    .fetch::<DwRows<R>, m![Latent % 8]>()
                    .collect::<DwRows<R>, m![Latent % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                    .vector_stash()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                    .vector_intra_slice_reduce::<Latent, DwRows<R>, m![1 # 4]>(
                        IntraSliceReduceOpF32::Add,
                    )
                    .vector_fp_div(const { Latent::SIZE as f32 })
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_inter_slice_reduce::<DwStatSlices<R>, DwRows<R>>(
                        InterSliceReduceOpF32::Add,
                    )
                    .vector_final()
                    .commit_trim::<m![1 # 8]>()
                    .commit();
            // SAFETY: every feature slice of a row holds the identical all-reduced row variance.
            let var_dm: DmTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
                unsafe { var_stat.reshape() };
            let inv_vrf: VrfTensor<f32, Chip, DwCl<CL>, DwSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
                device
                    .sub
                    .begin(var_dm.view())
                    .fetch::<DwRows<R>, m![1 # 8]>()
                    .collect::<DwRows<R>, m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, CONVNEXT_LN_EPS)
                    .vector_fp_unary(FpUnaryOp::Sqrt)
                    .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .to_vrf();
            drop(var_dm);

            let out_dm: DmTensor<bf16, Chip, DwCl<CL>, DwSlices<R>, m![{ DwRows<R> }, Latent % 8]> =
                device
                    .main
                    .begin(centered.view())
                    .fetch::<DwRows<R>, m![Latent % 8]>()
                    .collect::<DwRows<R>, m![Latent % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &ln_w_vrf)
                    .vector_fp_binary(FpBinaryOp::AddF, &ln_b_vrf)
                    .vector_widen_concat::<DwRows<R>, m![Latent % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Latent % 8 # 16]>()
                    .commit_trim::<m![Latent % 8]>()
                    .commit();
            out_dm.view().to_hbm_view(
                &mut device.tdma,
                out_hbm.view_mut().tile::<m![{ DwWaveAxis<CL> }], 1, m![
                    { DwWaveAxis<CL> } = 1 #{!} ({ DwWaveAxis<CL> }),
                    { Symbol<ClusterOf<CL>> },
                    { Symbol<HalfRows<R>> },
                    Latent
                ]>(wave),
            );
        }
        // SAFETY: `DwWaves * CL * HalfRows == R`.
        unsafe { out_hbm.reshape() }
    }
}

/// Fused `ConvNeXt` block as one device launch: `DepthwiseConv7Norm -> CausalDense1Gelu2x ->
/// CausalDense1Residual`, tiled by `Tile` rows per cluster (`Tile32` for 128/256/512, `Tile40` for
/// 160/320).
#[derive(DeviceSend)]
pub struct ConvNeXtLaunch<'a, Tile: AxisName, const CL: usize = 2> {
    pub block: &'a ConvNeXt,
    pub tile: core::marker::PhantomData<Tile>,
}

impl<X, Tile: AxisName, const CL: usize> !Op<X> for ConvNeXtLaunch<'_, Tile, CL> {}

impl<'x, R: AxisName, Tile: AxisName, const CL: usize, E>
    Module<
        (
            &'x [HbmTensor<bf16, Chip, m![R, Latent]>; TAPS],
            &'x HbmTensor<bf16, Chip, m![R, Latent]>,
        ),
        E,
        &mut (),
    > for ConvNeXtLaunch<'_, Tile, CL>
{
    type Output = HbmTensor<bf16, Chip, m![R, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (windows, x): (
            &'x [HbmTensor<bf16, Chip, m![R, Latent]>; TAPS],
            &'x HbmTensor<bf16, Chip, m![R, Latent]>,
        ),
    ) -> Self::Output {
        let block = self.block;
        let normed = Op::forward(
            &DepthwiseConv7Norm::<CL> {
                weight: &block.dw_weight,
                bias: &block.dw_bias,
                norm_weight: &block.norm_weight,
                norm_bias: &block.norm_bias,
            },
            &mut *device,
            windows,
        );
        let wide = Op::forward(
            &CausalDense1Gelu2x::<Latent, Expanded, Tap1, Tile, CL> {
                conv: &block.pwconv1,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed,
        );
        Op::forward(
            &CausalDense1Residual::<Expanded, Latent, Tap1, Tile, CL> {
                conv: &block.pwconv2,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            (&wide, x),
        )
    }
}

/// An upsampler of `upsample`: a transposed convolution of stride and taps two into both phases of
/// the latent, then a ConvNeXt block.
#[derive(DeviceSend)]
pub struct Upsample {
    pub transpose: CausalConv<Latent, Phases, Tap1>,
    pub block: ConvNeXt,
}

/// Framed 4-PE `DepthwiseConv7Norm`: hoists all 7 depthwise weights into VRF once and loads
/// `8` halo + `QR` body rows ONCE per wave into FP32 DM (1 DM-sliding read instead of 7x HBM reads).
fn run_depthwise_conv7_norm_framed_pe4<
    R: AxisName,
    FR: AxisName,
    Half: causal::FramedSlice,
    const PAD: usize,
    const QR: usize,
>(
    device: &mut Device,
    block: &ConvNeXt,
    in_buf: &HbmTensor<bf16, Chip, m![FR, Latent]>,
) -> HbmTensor<bf16, Chip, m![R, Latent]> {
    const {
        assert!(Half::SIZE == HalfRows::<R>::SIZE);
        assert!(R::SIZE == DwWaves::<1>::SIZE * HalfRows::<R>::SIZE);
        assert!(FR::SIZE.is_multiple_of(Half::SIZE) && PAD >= 8);
        assert!(QR == QuarterRows::<R>::SIZE && QR.is_multiple_of(8));
        assert!(FR::SIZE.is_multiple_of(QR));
    }
    type DwExt<const Q: usize> = Symbol<causal::ExtRow7<8, Q>>;

    let bias_dm: DmTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![Latent % 8]> =
        block.dw_bias.to_dm(&mut device.tdma);
    let bias_vrf: VrfTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![Latent % 8]> = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![1], m![Latent % 8]>()
        .collect::<m![1], m![Latent % 8]>()
        .to_vrf();
    drop(bias_dm);

    let ln_w_dm: DmTensor<bf16, Chip, DwCl<1>, DwSlices<R>, m![Latent % 8]> =
        block.norm_weight.to_dm(&mut device.tdma);
    let ln_w_vrf: VrfTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![Latent % 8]> = device
        .sub
        .begin(ln_w_dm.view())
        .fetch::<m![1], m![Latent % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Latent % 8]>()
        .to_vrf();
    drop(ln_w_dm);

    let ln_b_dm: DmTensor<bf16, Chip, DwCl<1>, DwSlices<R>, m![Latent % 8]> =
        block.norm_bias.to_dm(&mut device.tdma);
    let ln_b_vrf: VrfTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![Latent % 8]> = device
        .sub
        .begin(ln_b_dm.view())
        .fetch::<m![1], m![Latent % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![1], m![Latent % 8]>()
        .to_vrf();
    drop(ln_b_dm);

    let load_w = |device: &mut Device, w: &HbmTensor<bf16, Chip, m![Latent]>| {
        let w_dm: DmTensor<bf16, Chip, DwCl<1>, DwSlices<R>, m![Latent % 8]> =
            w.to_dm(&mut device.tdma);
        let w_vrf: VrfTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![Latent % 8]> = device
            .sub
            .begin(w_dm.view())
            .fetch::<m![1], m![Latent % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![1], m![Latent % 8]>()
            .to_vrf();
        drop(w_dm);
        w_vrf
    };
    let w_vrfs = [
        load_w(device, &block.dw_weight[0]),
        load_w(device, &block.dw_weight[1]),
        load_w(device, &block.dw_weight[2]),
        load_w(device, &block.dw_weight[3]),
        load_w(device, &block.dw_weight[4]),
        load_w(device, &block.dw_weight[5]),
        load_w(device, &block.dw_weight[6]),
    ];

    let mut out_hbm: HbmTensor<
        bf16,
        Chip,
        m![{ DwWaveAxis<1> }, { Symbol<ClusterOf<1>> }, { Symbol<HalfRows<R>> }, Latent],
    > = HbmTensor::new();

    for wave in 0..DwWaves::<1>::SIZE {
        let h_dm: DmTensor<bf16, Chip, DwCl<1>, DwSlices<R>, m![{ DwExt<QR> } = 8, Latent % 8]> =
            if const { QR == 8 } {
                let halo_view: HbmTensorView<
                    '_,
                    bf16,
                    Chip,
                    m![{ Symbol<HalfRows<R>> } # FR, Latent],
                > = unsafe { Half::slice_framed(in_buf, PAD - 8 + wave * Half::SIZE).reshape() };
                let dm: DmTensor<bf16, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, Latent % 8]> =
                    halo_view.to_dm(&mut device.tdma);
                unsafe { dm.reshape() }
            } else {
                let halo_view: HbmTensorView<
                    '_,
                    bf16,
                    Chip,
                    m![{ Symbol<HalfRows<R>> } # FR, Latent],
                > = unsafe { Half::slice_framed(in_buf, PAD - 8 + wave * Half::SIZE).reshape() };
                let dm: DmTensor<
                    bf16,
                    Chip,
                    DwCl<1>,
                    DwSlices<R>,
                    m![{ Symbol<HalfRows<R>> } % ({ Symbol<QuarterRows<R>> }) = 8, Latent % 8],
                > = halo_view
                    .tile::<DwRows<R>, 8, m![
                        { Symbol<HalfRows<R>> } / ({ Symbol<QuarterRows<R>> }) # ({ Symbol<causal::DivAxis<FR, QuarterRows<R>>> }),
                        { Symbol<HalfRows<R>> } % ({ Symbol<QuarterRows<R>> }) = 8 # ({ Symbol<QuarterRows<R>> }),
                        Latent
                    ]>(0)
                    .to_dm(&mut device.tdma);
                unsafe { dm.reshape() }
            };
        let body_view: HbmTensorView<'_, bf16, Chip, m![{ Symbol<HalfRows<R>> } # FR, Latent]> =
            unsafe { Half::slice_framed(in_buf, PAD + wave * Half::SIZE).reshape() };
        let body_dm: DmTensor<bf16, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, Latent % 8]> =
            body_view.to_dm(&mut device.tdma);
        let b_dm: DmTensor<
            bf16,
            Chip,
            DwCl<1>,
            DwSlices<R>,
            m![{ DwExt<QR> } = { QR }, Latent % 8],
        > = unsafe { body_dm.reshape() };

        let mut ext_dm: DmTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![{ DwExt<QR> }, Latent % 8]> =
            DmTensor::new();
        device
            .main
            .begin(h_dm.view())
            .fetch::<m![{ DwExt<QR> } = 8], m![Latent % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ DwExt<QR> } = 8], m![Latent % 8]>()
            .commit_trim::<m![Latent % 8]>()
            .commit_view(
                ext_dm
                    .view_mut()
                    .tile::<DwExt<QR>, 8, m![{ DwExt<QR> } = 8 #{!} ({ DwExt<QR> }), Latent % 8]>(
                        0,
                    ),
            );
        drop(h_dm);
        device
            .main
            .begin(b_dm.view())
            .fetch::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
            .commit_trim::<m![Latent % 8]>()
            .commit_view(ext_dm.view_mut().tile::<
                DwExt<QR>,
                QR,
                m![{ DwExt<QR> } = { QR } #{!} ({ DwExt<QR> }), Latent % 8],
            >(8));
        drop(b_dm);

        let mut acc_ext: DmTensor<
            f32,
            Chip,
            DwCl<1>,
            DwSlices<R>,
            m![{ DwExt<QR> } = { QR }, Latent % 8],
        > = DmTensor::new();
        #[unroll]
        for tap in 0..TAPS {
            let tap_view = ext_dm
                .view()
                .tile::<DwExt<QR>, QR, m![{ DwExt<QR> } = { QR } # ({ DwExt<QR> }), Latent % 8]>(
                    2 + tap,
                );
            acc_ext = if tap == 0 {
                device
                    .main
                    .begin(tap_view)
                    .fetch::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .collect::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ DwExt<QR> } = { QR }, Latent % 8 / 4], m![Latent % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrfs[tap])
                    .vector_fp_binary(FpBinaryOp::AddF, &bias_vrf)
                    .vector_widen_concat::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .vector_final()
                    .commit_trim::<m![Latent % 8]>()
                    .commit()
            } else {
                let prev_vrf: VrfTensor<
                    f32,
                    Chip,
                    DwCl<1>,
                    DwSlices<R>,
                    m![{ DwExt<QR> } = { QR }, Latent % 8],
                > = device
                    .sub
                    .begin(acc_ext.view())
                    .fetch::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .collect::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .to_vrf();
                let next = device
                    .main
                    .begin(tap_view)
                    .fetch::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .collect::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![{ DwExt<QR> } = { QR }, Latent % 8 / 4], m![Latent % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrfs[tap])
                    .vector_fp_binary(FpBinaryOp::AddF, &prev_vrf)
                    .vector_widen_concat::<m![{ DwExt<QR> } = { QR }], m![Latent % 8]>()
                    .vector_final()
                    .commit_trim::<m![Latent % 8]>()
                    .commit();
                drop(prev_vrf);
                next
            };
        }
        drop(ext_dm);
        let acc: DmTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, Latent % 8]> =
            unsafe { acc_ext.reshape() };

        let mean_stat: DmTensor<f32, Chip, DwCl<1>, DwStatSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
            device
                .main
                .begin(acc.view())
                .fetch::<DwRows<R>, m![Latent % 8]>()
                .collect::<DwRows<R>, m![Latent % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                .vector_intra_slice_reduce::<Latent, DwRows<R>, m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div(const { Latent::SIZE as f32 })
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<DwStatSlices<R>, DwRows<R>>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        let mean_dm: DmTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
            unsafe { mean_stat.reshape() };
        let mean_vrf: VrfTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, 1 # 8]> = device
            .sub
            .begin(mean_dm.view())
            .fetch::<DwRows<R>, m![1 # 8]>()
            .collect::<DwRows<R>, m![1 # 8]>()
            .to_vrf();

        let centered: DmTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, Latent % 8]> =
            device
                .main
                .begin(acc.view())
                .fetch::<DwRows<R>, m![Latent % 8]>()
                .collect::<DwRows<R>, m![Latent % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &mean_vrf)
                .vector_widen_concat::<DwRows<R>, m![Latent % 8]>()
                .vector_final()
                .commit_trim::<m![Latent % 8]>()
                .commit();
        drop(mean_vrf);
        drop(mean_dm);
        drop(acc);

        let var_stat: DmTensor<f32, Chip, DwCl<1>, DwStatSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
            device
                .main
                .begin(centered.view())
                .fetch::<DwRows<R>, m![Latent % 8]>()
                .collect::<DwRows<R>, m![Latent % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                .vector_stash()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
                .vector_intra_slice_reduce::<Latent, DwRows<R>, m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div(const { Latent::SIZE as f32 })
                .vector_widen_pad::<m![1 # 8]>()
                .vector_inter_slice_reduce::<DwStatSlices<R>, DwRows<R>>(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        let var_dm: DmTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, 1 # 8]> =
            unsafe { var_stat.reshape() };
        let inv_vrf: VrfTensor<f32, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, 1 # 8]> = device
            .sub
            .begin(var_dm.view())
            .fetch::<DwRows<R>, m![1 # 8]>()
            .collect::<DwRows<R>, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, CONVNEXT_LN_EPS)
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf();
        drop(var_dm);

        let out_dm: DmTensor<bf16, Chip, DwCl<1>, DwSlices<R>, m![{ DwRows<R> }, Latent % 8]> =
            device
                .main
                .begin(centered.view())
                .fetch::<DwRows<R>, m![Latent % 8]>()
                .collect::<DwRows<R>, m![Latent % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ DwRows<R> }, Latent % 8 / 4], m![Latent % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &ln_w_vrf)
                .vector_fp_binary(FpBinaryOp::AddF, &ln_b_vrf)
                .vector_widen_concat::<DwRows<R>, m![Latent % 8]>()
                .vector_final()
                .cast::<bf16, m![Latent % 8 # 16]>()
                .commit_trim::<m![Latent % 8]>()
                .commit();
        drop(centered);
        drop(inv_vrf);
        out_dm.view().to_hbm_view(
            &mut device.tdma,
            out_hbm.view_mut().tile::<m![{ DwWaveAxis<1> }], 1, m![
                { DwWaveAxis<1> } = 1 #{!} ({ DwWaveAxis<1> }),
                { Symbol<ClusterOf<1>> },
                { Symbol<HalfRows<R>> },
                Latent
            ]>(wave),
        );
        drop(out_dm);
    }
    unsafe { out_hbm.reshape() }
}

/// Single-launch 4-PE `upsample[0] -> upsample[1]` (`[R, Latent] -> [4*R, Latent]`), replacing 4
/// separate host-dispatched launches with 1 launch (writes straight into `framed.conv0[LEAD..]`).
#[derive(DeviceSend)]
pub struct UpsamplePe4<
    'a,
    R2: AxisName,
    R4: AxisName,
    TTile0: causal::FramedSlice,
    CTile0: causal::FramedSlice,
    H2: causal::FramedSlice,
    TTile1: causal::FramedSlice,
    CTile1: causal::FramedSlice,
    H4: causal::FramedSlice,
    const PAD_P0: usize,
    const PAD2: usize,
    const PAD_P1: usize,
    const PAD4: usize,
    const QR2: usize,
    const QR4: usize,
> {
    pub upsample: &'a [Upsample; 2],
    pub marker: core::marker::PhantomData<(R2, R4, TTile0, CTile0, H2, TTile1, CTile1, H4)>,
}

impl<
    X,
    R2: AxisName,
    R4: AxisName,
    TTile0: causal::FramedSlice,
    CTile0: causal::FramedSlice,
    H2: causal::FramedSlice,
    TTile1: causal::FramedSlice,
    CTile1: causal::FramedSlice,
    H4: causal::FramedSlice,
    const PAD_P0: usize,
    const PAD2: usize,
    const PAD_P1: usize,
    const PAD4: usize,
    const QR2: usize,
    const QR4: usize,
> !Op<X>
    for UpsamplePe4<
        '_,
        R2,
        R4,
        TTile0,
        CTile0,
        H2,
        TTile1,
        CTile1,
        H4,
        PAD_P0,
        PAD2,
        PAD_P1,
        PAD4,
        QR2,
        QR4,
    >
{
}

impl<
    'x,
    R: AxisName,
    R2: AxisName,
    R4: AxisName,
    TTile0: causal::FramedSlice,
    CTile0: causal::FramedSlice,
    H2: causal::FramedSlice,
    TTile1: causal::FramedSlice,
    CTile1: causal::FramedSlice,
    H4: causal::FramedSlice,
    const PAD_P0: usize,
    const PAD2: usize,
    const PAD_P1: usize,
    const PAD4: usize,
    const QR2: usize,
    const QR4: usize,
    E,
> Module<&'x HbmTensor<bf16, Chip, m![R, Latent]>, E, &mut ()>
    for UpsamplePe4<
        '_,
        R2,
        R4,
        TTile0,
        CTile0,
        H2,
        TTile1,
        CTile1,
        H4,
        PAD_P0,
        PAD2,
        PAD_P1,
        PAD4,
        QR2,
        QR4,
    >
{
    type Output = HbmTensor<bf16, Chip, m![R4, Latent]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![R, Latent]>,
    ) -> Self::Output {
        use causal::{
            Pad8, run_dense1_into_framed_pe4, run_dense1_res_from_framed_pe4, zero_lead_at_pe4,
        };
        const {
            assert!(R2::SIZE == 2 * R::SIZE);
            assert!(R4::SIZE == 2 * R2::SIZE);
            assert!(PAD2 == 2 * PAD_P0);
            assert!(PAD4 == 2 * PAD_P1);
        }
        let [first, second] = self.upsample;

        // Stage 0: upsample[0].transpose -> framed twice_buf -> upsample[0].block -> x2.
        let mut twice_phased: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R, PAD_P0>> }, Phases]> =
            HbmTensor::new();
        run_dense1_into_framed_pe4::<R, FramedAxis<R, PAD_P0>, Latent, Phases, Tap1, TTile0, PAD_P0>(
            device,
            &first.transpose,
            x,
            &mut twice_phased,
        );
        let mut twice_buf: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R2, PAD2>> }, Latent]> =
            unsafe { twice_phased.reshape() };
        zero_lead_at_pe4::<FramedAxis<R2, PAD2>, Pad8, Latent>(device, &mut twice_buf, PAD2 - 8);
        let normed0 = run_depthwise_conv7_norm_framed_pe4::<R2, FramedAxis<R2, PAD2>, H2, PAD2, QR2>(
            device,
            &first.block,
            &twice_buf,
        );
        let wide0 = Op::forward(
            &CausalDense1Gelu2x::<Latent, Expanded, Tap1, CTile0, 1> {
                conv: &first.block.pwconv1,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed0,
        );
        drop(normed0);
        let x2 = run_dense1_res_from_framed_pe4::<
            R2,
            FramedAxis<R2, PAD2>,
            Expanded,
            Latent,
            Tap1,
            CTile0,
            PAD2,
        >(device, &first.block.pwconv2, &wide0, &twice_buf);
        drop(wide0);
        drop(twice_buf);

        // Stage 1: upsample[1].transpose -> framed latents_buf -> upsample[1].block -> [R4, Latent].
        let mut latents_phased: HbmTensor<
            bf16,
            Chip,
            m![{ Symbol<FramedAxis<R2, PAD_P1>> }, Phases],
        > = HbmTensor::new();
        run_dense1_into_framed_pe4::<
            R2,
            FramedAxis<R2, PAD_P1>,
            Latent,
            Phases,
            Tap1,
            TTile1,
            PAD_P1,
        >(device, &second.transpose, &x2, &mut latents_phased);
        drop(x2);
        let mut latents_buf: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R4, PAD4>> }, Latent]> =
            unsafe { latents_phased.reshape() };
        zero_lead_at_pe4::<FramedAxis<R4, PAD4>, Pad8, Latent>(device, &mut latents_buf, PAD4 - 8);
        let normed1 = run_depthwise_conv7_norm_framed_pe4::<R4, FramedAxis<R4, PAD4>, H4, PAD4, QR4>(
            device,
            &second.block,
            &latents_buf,
        );
        let wide1 = Op::forward(
            &CausalDense1Gelu2x::<Latent, Expanded, Tap1, CTile1, 1> {
                conv: &second.block.pwconv1,
                tile: core::marker::PhantomData,
            },
            &mut *device,
            &normed1,
        );
        drop(normed1);
        run_dense1_res_from_framed_pe4::<
            R4,
            FramedAxis<R4, PAD4>,
            Expanded,
            Latent,
            Tap1,
            CTile1,
            PAD4,
        >(device, &second.block.pwconv2, &wide1, &latents_buf)
    }
}

/// `Qwen3TTSTokenizerV2DecoderDecoderResidualUnit` over unpadded `[R, C]` rows: fused 1-read
/// DM-sliding `act1 -> conv1` (`CausalSnakeLaunch7` / `CausalSnakeLaunch7Full`), then fused
/// `UnitTail` (`act2 -> conv2 + res`).
#[derive(DeviceSend)]
pub struct Unit<C: Twin, W = CausalConv7<C, <C as Twin>::Out>> {
    pub act1: Snake<C>,
    pub conv1: W,
    pub act2: Snake<C>,
    pub conv2: CausalConv<C, C::Out, Tap1>,
}

/// Fused tail of a residual unit (`act2 (in-DM SnakeBeta) -> conv2 (1x1) -> residual add`) as one
/// device launch with zero intermediate HBM roundtrip for the activation.
#[derive(DeviceSend)]
pub struct UnitTail<
    'a,
    R: AxisName,
    C: Twin,
    Tile: AxisName,
    W = CausalConv7<C, <C as Twin>::Out>,
    const CL: usize = 2,
> {
    pub unit: &'a Unit<C, W>,
    pub marker: core::marker::PhantomData<(R, Tile)>,
}

impl<X, R: AxisName, C: Twin, Tile: AxisName, W, const CL: usize> !Op<X>
    for UnitTail<'_, R, C, Tile, W, CL>
{
}

impl<'x, R, C, Tile, W, const CL: usize, E>
    Module<
        (
            &'x HbmTensor<bf16, Chip, m![R, { Symbol<C::Out> }]>,
            &'x HbmTensor<bf16, Chip, m![R, C]>,
        ),
        E,
        &mut (),
    > for UnitTail<'_, R, C, Tile, W, CL>
where
    R: AxisName,
    C: Twin,
    Tile: AxisName,
{
    type Output = HbmTensor<bf16, Chip, m![R, C]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (x_res, filtered): (
            &'x HbmTensor<bf16, Chip, m![R, { Symbol<C::Out> }]>,
            &'x HbmTensor<bf16, Chip, m![R, C]>,
        ),
    ) -> Self::Output {
        let launch = CausalSnakeResidualLaunch::<C, C::Out, Tap1, Tile, CL> {
            snake: &self.unit.act2,
            conv: &self.unit.conv2,
            tile: core::marker::PhantomData,
        };
        let sum = launch.forward(&mut *device, (), &mut (), (filtered, x_res));
        // SAFETY: `R * C::Out == R * C`.
        unsafe { sum.reshape() }
    }
}

/// Fused final 2-tap output convolution + `[-1, 1]` clamp as one device launch.
#[derive(DeviceSend)]
pub struct OutputHead<'a>(pub &'a [Biased<Window, Samples>; 2]);

impl<X> !Op<X> for OutputHead<'_> {}

impl<'x, B: AxisName, E> Module<&'x [HbmTensor<bf16, Chip, m![B, Window]>; 2], E, &mut ()>
    for OutputHead<'_>
{
    type Output = HbmTensor<bf16, Chip, m![B, Samples]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        windows: &'x [HbmTensor<bf16, Chip, m![B, Window]>; 2],
    ) -> Self::Output {
        type UnitClamp =
            Clamp<F32<{ (-1.0_f32).to_bits() as usize }>, F32<{ 1.0_f32.to_bits() as usize }>>;
        let wave = Convolution(self.0).forward(&mut *device, (), &mut (), windows);
        Op::forward(&UnitClamp::default(), &mut *device, &wave)
    }
}

/// `Qwen3TTSTokenizerV2DecoderDecoderBlock`: SnakeBeta over `In` channels (fused directly into
/// `transpose` for blocks 2..4), transposed convolution `T`, then three residual units at
/// [`DILATIONS`].
#[derive(DeviceSend)]
pub struct Block<T, C: Twin, In: AxisName = First, W = CausalConv7<C, <C as Twin>::Out>> {
    pub snake: Snake<In>,
    pub transpose: T,
    pub units: [Unit<C, W>; 3],
}

/// Single-launch 4-PE waveform decoder (`block1..4 + output`): executes all 4 transposed
/// convolutions, 12 residual units with in-launch zero-padded ping-pong HBM buffers, and the fused
/// final `SnakeBeta -> 7-tap conv -> [-1, 1] clamp` in ONE device launch (replacing 30 launches).
#[derive(DeviceSend)]
pub struct WaveformSpanPe4<
    'a,
    R1: AxisName,
    R2: AxisName,
    R3: AxisName,
    R4: AxisName,
    ROut: AxisName,
    CopyTile: causal::FramedSlice,
    CopyStep: AxisName,
    B1T: causal::FramedSlice,
    B1U: causal::FramedSlice,
    B2T: causal::FramedSlice,
    B2U: causal::FramedSlice,
    B3T: causal::FramedSlice,
    B3U: causal::FramedSlice,
    B4T: causal::FramedSlice,
    B4U: causal::FramedSlice,
    const CRW: usize,
    const PAD0: usize,
    const PAD1: usize,
    const PAD2_IN: usize,
    const PAD2: usize,
    const PAD3_IN: usize,
    const PAD3: usize,
    const PAD4_IN: usize,
    const PAD4: usize,
    const PAD4_B: usize,
    const B1H1: usize,
    const B1H3: usize,
    const B1H9: usize,
    const B1URW: usize,
    const B2TRW: usize,
    const B2H1: usize,
    const B2H3: usize,
    const B2H9: usize,
    const B2URW: usize,
    const B3TRW: usize,
    const B3H1: usize,
    const B3H3: usize,
    const B3H9: usize,
    const B3URW: usize,
    const B4TRW: usize,
    const B4H1: usize,
    const B4H3: usize,
    const B4H9: usize,
    const B4URW: usize,
    const OUT_WAVE: usize,
> {
    pub block1_snake: &'a Snake<First>,
    pub block1_transpose: &'a [CausalConv<First, FirstOut, Tap2>; 4],
    pub block1_units: &'a [Unit<Second, CausalConv7Full<Second, SecondOut>>; 3],
    pub block2:
        &'a Block<CausalConv<Second, Phased2, Tap2>, Third, Second, CausalConv7<Third, ThirdOut>>,
    pub block3:
        &'a Block<CausalConv<Third, Phased3, Tap2>, Fourth, Third, CausalConv7<Fourth, FourthOut>>,
    pub block4: &'a Block<
        CausalConv2Full<Fourth, Phased4>,
        Fifth,
        Fourth,
        CausalConv7Full<Fifth, FifthOut>,
    >,
    pub snake: &'a Snake<Fifth>,
    pub output_head: &'a OutputConv7<Fifth>,
    pub marker: core::marker::PhantomData<(
        R1,
        R2,
        R3,
        R4,
        ROut,
        CopyTile,
        CopyStep,
        B1T,
        B1U,
        B2T,
        B2U,
        B3T,
        B3U,
        B4T,
        B4U,
    )>,
}

pub type WaveformSpan6Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1_6,
    Rows2_6,
    Rows3_6,
    Rows4_6,
    Rows4_8,
    causal::CopyTile24,
    causal::Row3,
    Tile24,
    Tile192,
    Tile96,
    Tile960,
    Tile480,
    Tile3840,
    Tile3840,
    Tile11520,
    3,
    24,
    192,
    192,
    960,
    960,
    3840,
    3840,
    11520,
    34560,
    6,
    24,
    96,
    96,
    24,
    6,
    20,
    60,
    60,
    30,
    6,
    20,
    60,
    60,
    60,
    6,
    18,
    90,
    90,
    15360,
>;

pub type WaveformSpan8Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1_8,
    Rows2_8,
    Rows3_8,
    Rows4_8,
    Rows4_8,
    causal::CopyTile32,
    causal::Four,
    Tile32,
    Tile256,
    Tile128,
    Tile1280,
    Tile640,
    Tile5120,
    Tile5120,
    Tile15360,
    4,
    32,
    256,
    256,
    1280,
    2560,
    10240,
    20480,
    61440,
    61440,
    8,
    32,
    64,
    128,
    32,
    8,
    20,
    80,
    80,
    40,
    8,
    20,
    80,
    80,
    80,
    6,
    20,
    60,
    120,
    15360,
>;

pub type WaveformSpan16Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1_16,
    Rows2_16,
    Rows3_16,
    Rows4_16,
    Rows4_16,
    causal::CopyTile32,
    causal::Four,
    Tile32,
    Tile256,
    Tile128,
    Tile1280,
    Tile640,
    Tile5120,
    Tile5120,
    Tile15360,
    4,
    32,
    256,
    256,
    1280,
    2560,
    10240,
    20480,
    61440,
    61440,
    8,
    32,
    64,
    128,
    32,
    8,
    20,
    80,
    80,
    40,
    8,
    20,
    80,
    80,
    80,
    6,
    20,
    60,
    120,
    30720,
>;

pub type WaveformSpan24Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1_24,
    Rows2_24,
    Rows3_24,
    Rows4_24,
    Rows4,
    causal::CopyTile32,
    causal::Four,
    Tile32,
    Tile256,
    Tile128,
    Tile1280,
    Tile640,
    Tile5120,
    Tile5120,
    Tile15360,
    4,
    32,
    256,
    256,
    1280,
    2560,
    10240,
    20480,
    61440,
    76800,
    8,
    32,
    64,
    128,
    32,
    8,
    20,
    80,
    80,
    40,
    8,
    20,
    80,
    80,
    80,
    6,
    20,
    60,
    120,
    61440,
>;

pub type WaveformSpan32Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1,
    Rows2,
    Rows3,
    Rows4,
    Rows4,
    causal::CopyTile32,
    causal::Four,
    Tile32,
    Tile256,
    Tile128,
    Tile1280,
    Tile640,
    Tile5120,
    Tile10240,
    Tile30720,
    4,
    32,
    256,
    256,
    1280,
    2560,
    10240,
    20480,
    61440,
    61440,
    8,
    32,
    64,
    128,
    32,
    8,
    20,
    80,
    80,
    40,
    8,
    20,
    80,
    80,
    160,
    6,
    20,
    60,
    240,
    61440,
>;

pub type WaveformSpan48Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1_48,
    Rows2_48,
    Rows3_48,
    Rows4_48,
    Rows4_64,
    causal::CopyTile32,
    causal::Four,
    Tile32,
    Tile256,
    Tile128,
    Tile1280,
    Tile640,
    Tile5120,
    Tile10240,
    Tile30720,
    4,
    32,
    256,
    256,
    1280,
    2560,
    10240,
    10240,
    30720,
    92160,
    8,
    32,
    64,
    128,
    32,
    8,
    20,
    80,
    80,
    40,
    8,
    20,
    80,
    80,
    160,
    6,
    20,
    60,
    240,
    61440,
>;

pub type WaveformSpan64Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1_64,
    Rows2_64,
    Rows3_64,
    Rows4_64,
    Rows4_64,
    causal::CopyTile32,
    causal::Four,
    Tile32,
    Tile256,
    Tile128,
    Tile1280,
    Tile640,
    Tile5120,
    Tile10240,
    Tile30720,
    4,
    32,
    256,
    256,
    1280,
    2560,
    10240,
    20480,
    61440,
    61440,
    8,
    32,
    64,
    128,
    32,
    8,
    20,
    80,
    80,
    40,
    8,
    20,
    80,
    80,
    160,
    6,
    20,
    60,
    240,
    61440,
>;

pub type WaveformSpan80Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1_80,
    Rows2_80,
    Rows3_80,
    Rows4_80,
    Rows4_96,
    causal::CopyTile32,
    causal::Four,
    Tile32,
    Tile256,
    Tile128,
    Tile1280,
    Tile640,
    Tile5120,
    Tile10240,
    Tile30720,
    4,
    32,
    256,
    256,
    1280,
    2560,
    10240,
    10240,
    30720,
    92160,
    8,
    32,
    64,
    128,
    32,
    8,
    20,
    80,
    80,
    40,
    8,
    20,
    80,
    80,
    160,
    6,
    20,
    60,
    240,
    61440,
>;

pub type WaveformSpan96Pe4<'a> = WaveformSpanPe4<
    'a,
    Rows1_96,
    Rows2_96,
    Rows3_96,
    Rows4_96,
    Rows4_96,
    causal::CopyTile32,
    causal::Four,
    Tile32,
    Tile256,
    Tile128,
    Tile1280,
    Tile640,
    Tile5120,
    Tile10240,
    Tile30720,
    4,
    32,
    256,
    256,
    1280,
    2560,
    10240,
    10240,
    30720,
    61440,
    8,
    32,
    64,
    128,
    32,
    8,
    20,
    80,
    80,
    40,
    8,
    20,
    80,
    80,
    160,
    6,
    20,
    60,
    240,
    61440,
>;

impl<
    X,
    R1: AxisName,
    R2: AxisName,
    R3: AxisName,
    R4: AxisName,
    ROut: AxisName,
    CopyTile: causal::FramedSlice,
    CopyStep: AxisName,
    B1T: causal::FramedSlice,
    B1U: causal::FramedSlice,
    B2T: causal::FramedSlice,
    B2U: causal::FramedSlice,
    B3T: causal::FramedSlice,
    B3U: causal::FramedSlice,
    B4T: causal::FramedSlice,
    B4U: causal::FramedSlice,
    const CRW: usize,
    const PAD0: usize,
    const PAD1: usize,
    const PAD2_IN: usize,
    const PAD2: usize,
    const PAD3_IN: usize,
    const PAD3: usize,
    const PAD4_IN: usize,
    const PAD4: usize,
    const PAD4_B: usize,
    const B1H1: usize,
    const B1H3: usize,
    const B1H9: usize,
    const B1URW: usize,
    const B2TRW: usize,
    const B2H1: usize,
    const B2H3: usize,
    const B2H9: usize,
    const B2URW: usize,
    const B3TRW: usize,
    const B3H1: usize,
    const B3H3: usize,
    const B3H9: usize,
    const B3URW: usize,
    const B4TRW: usize,
    const B4H1: usize,
    const B4H3: usize,
    const B4H9: usize,
    const B4URW: usize,
    const OUT_WAVE: usize,
> !Op<X>
    for WaveformSpanPe4<
        '_,
        R1,
        R2,
        R3,
        R4,
        ROut,
        CopyTile,
        CopyStep,
        B1T,
        B1U,
        B2T,
        B2U,
        B3T,
        B3U,
        B4T,
        B4U,
        CRW,
        PAD0,
        PAD1,
        PAD2_IN,
        PAD2,
        PAD3_IN,
        PAD3,
        PAD4_IN,
        PAD4,
        PAD4_B,
        B1H1,
        B1H3,
        B1H9,
        B1URW,
        B2TRW,
        B2H1,
        B2H3,
        B2H9,
        B2URW,
        B3TRW,
        B3H1,
        B3H3,
        B3H9,
        B3URW,
        B4TRW,
        B4H1,
        B4H3,
        B4H9,
        B4URW,
        OUT_WAVE,
    >
{
}

impl<
    'x,
    R0: AxisName,
    R1: AxisName,
    R2: AxisName,
    R3: AxisName,
    R4: AxisName,
    ROut: AxisName,
    CopyTile: causal::FramedSlice,
    CopyStep: AxisName,
    B1T: causal::FramedSlice,
    B1U: causal::FramedSlice,
    B2T: causal::FramedSlice,
    B2U: causal::FramedSlice,
    B3T: causal::FramedSlice,
    B3U: causal::FramedSlice,
    B4T: causal::FramedSlice,
    B4U: causal::FramedSlice,
    const CRW: usize,
    const PAD0: usize,
    const PAD1: usize,
    const PAD2_IN: usize,
    const PAD2: usize,
    const PAD3_IN: usize,
    const PAD3: usize,
    const PAD4_IN: usize,
    const PAD4: usize,
    const PAD4_B: usize,
    const B1H1: usize,
    const B1H3: usize,
    const B1H9: usize,
    const B1URW: usize,
    const B2TRW: usize,
    const B2H1: usize,
    const B2H3: usize,
    const B2H9: usize,
    const B2URW: usize,
    const B3TRW: usize,
    const B3H1: usize,
    const B3H3: usize,
    const B3H9: usize,
    const B3URW: usize,
    const B4TRW: usize,
    const B4H1: usize,
    const B4H3: usize,
    const B4H9: usize,
    const B4URW: usize,
    const OUT_WAVE: usize,
    E,
> Module<&'x HbmTensor<bf16, Chip, m![R0, First]>, E, &mut ()>
    for WaveformSpanPe4<
        '_,
        R1,
        R2,
        R3,
        R4,
        ROut,
        CopyTile,
        CopyStep,
        B1T,
        B1U,
        B2T,
        B2U,
        B3T,
        B3U,
        B4T,
        B4U,
        CRW,
        PAD0,
        PAD1,
        PAD2_IN,
        PAD2,
        PAD3_IN,
        PAD3,
        PAD4_IN,
        PAD4,
        PAD4_B,
        B1H1,
        B1H3,
        B1H9,
        B1URW,
        B2TRW,
        B2H1,
        B2H3,
        B2H9,
        B2URW,
        B3TRW,
        B3H1,
        B3H3,
        B3H9,
        B3URW,
        B4TRW,
        B4H1,
        B4H3,
        B4H9,
        B4URW,
        OUT_WAVE,
    >
{
    type Output = HbmTensor<bf16, Chip, m![ROut]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        x: &'x HbmTensor<bf16, Chip, m![R0, First]>,
    ) -> Self::Output {
        use causal::{
            Four, Pad128, frame_snake_input_pe4, run_block1_transpose_presnaked_pe4,
            run_output_framed_pe4, run_snake_residual_into_framed_pe4, run_snake2_full_framed_pe4,
            run_snake2_split_framed_pe4, run_snake7_framed_pe4, run_snake7_full_framed_pe4,
            zero_lead_at_pe4,
        };
        const {
            assert!(R1::SIZE == 8 * R0::SIZE);
            assert!(R2::SIZE == 5 * R1::SIZE);
            assert!(R3::SIZE == 4 * R2::SIZE);
            assert!(R4::SIZE == 3 * R3::SIZE);
            assert!(ROut::SIZE >= R4::SIZE && PAD4 + ROut::SIZE <= R4::SIZE + PAD4_B);
            assert!(PAD1 == 8 * PAD0 && PAD1 >= 128);
            assert!(PAD2 == 5 * PAD2_IN && PAD2 >= 128);
            assert!(PAD3 == 4 * PAD3_IN && PAD3 >= 128);
            assert!(PAD4 == 3 * PAD4_IN && PAD4 >= 128);
        }

        // Block 1: SnakeBeta + frame x ONCE -> bit-exact 4-quarter transpose -> 3 single-TRF units.
        let mut first_buf: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R0, PAD0>> }, First]> =
            HbmTensor::new();
        frame_snake_input_pe4::<R0, FramedAxis<R0, PAD0>, CopyTile, CopyStep, First, PAD0, CRW>(
            device,
            self.block1_snake,
            x,
            &mut first_buf,
        );
        let mut second_phased: HbmTensor<
            bf16,
            Chip,
            m![{ Symbol<FramedAxis<R0, PAD0>> }, Four, FirstOut],
        > = HbmTensor::new();
        run_block1_transpose_presnaked_pe4::<
            R0,
            FramedAxis<R0, PAD0>,
            FramedAxis<R0, PAD0>,
            First,
            FirstOut,
            Tap2,
            B1T,
            PAD0,
            PAD0,
        >(
            device,
            self.block1_transpose,
            &first_buf,
            &mut second_phased,
        );
        drop(first_buf);
        // SAFETY: `(R0 + PAD0) * 4 * 1536 == (8 * R0 + PAD1) * 768 == (R1 + PAD1) * Second`.
        let mut second_a: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R1, PAD1>> }, Second]> =
            unsafe { second_phased.reshape() };
        zero_lead_at_pe4::<FramedAxis<R1, PAD1>, Pad128, Second>(device, &mut second_a, PAD1 - 128);
        let mut second_b: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R1, PAD1>> }, Second]> =
            HbmTensor::new();
        zero_lead_at_pe4::<FramedAxis<R1, PAD1>, Pad128, Second>(device, &mut second_b, PAD1 - 128);

        {
            let f0: HbmTensor<bf16, Chip, m![R1, Second]> = unsafe {
                run_snake7_full_framed_pe4::<
                    R1,
                    FramedAxis<R1, PAD1>,
                    Second,
                    SecondOut,
                    B1U,
                    PAD1,
                    1,
                    B1H1,
                    B1URW,
                >(
                    device,
                    &self.block1_units[0].act1,
                    &self.block1_units[0].conv1,
                    &second_a,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R1,
                FramedAxis<R1, PAD1>,
                FramedAxis<R1, PAD1>,
                Second,
                SecondOut,
                Tap1,
                B1U,
                PAD1,
            >(
                device,
                &self.block1_units[0].act2,
                &self.block1_units[0].conv2,
                &f0,
                &second_a,
                &mut second_b,
            );
            drop(f0);

            let f1: HbmTensor<bf16, Chip, m![R1, Second]> = unsafe {
                run_snake7_full_framed_pe4::<
                    R1,
                    FramedAxis<R1, PAD1>,
                    Second,
                    SecondOut,
                    B1U,
                    PAD1,
                    3,
                    B1H3,
                    B1URW,
                >(
                    device,
                    &self.block1_units[1].act1,
                    &self.block1_units[1].conv1,
                    &second_b,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R1,
                FramedAxis<R1, PAD1>,
                FramedAxis<R1, PAD1>,
                Second,
                SecondOut,
                Tap1,
                B1U,
                PAD1,
            >(
                device,
                &self.block1_units[1].act2,
                &self.block1_units[1].conv2,
                &f1,
                &second_b,
                &mut second_a,
            );
            drop(f1);

            let f2: HbmTensor<bf16, Chip, m![R1, Second]> = unsafe {
                run_snake7_full_framed_pe4::<
                    R1,
                    FramedAxis<R1, PAD1>,
                    Second,
                    SecondOut,
                    B1U,
                    PAD1,
                    9,
                    B1H9,
                    B1URW,
                >(
                    device,
                    &self.block1_units[2].act1,
                    &self.block1_units[2].conv1,
                    &second_a,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R1,
                FramedAxis<R1, PAD1>,
                FramedAxis<R1, PAD1>,
                Second,
                SecondOut,
                Tap1,
                B1U,
                PAD1,
            >(
                device,
                &self.block1_units[2].act2,
                &self.block1_units[2].conv2,
                &f2,
                &second_a,
                &mut second_b,
            );
            drop(f2);
        }
        drop(second_a);

        // Block 2: split transpose -> 3 `3+3+1` residual units.
        let mut third_phased: HbmTensor<
            bf16,
            Chip,
            m![{ Symbol<FramedAxis<R1, PAD2_IN>> }, Phased2],
        > = HbmTensor::new();
        run_snake2_split_framed_pe4::<
            R1,
            FramedAxis<R1, PAD1>,
            FramedAxis<R1, PAD2_IN>,
            Second,
            Phased2,
            Tap2,
            B2T,
            PAD1,
            PAD2_IN,
            B2TRW,
        >(
            device,
            &self.block2.snake,
            &self.block2.transpose,
            &second_b,
            &mut third_phased,
        );
        drop(second_b);
        // SAFETY: `(R1 + PAD2_IN) * 1920 == (5 * R1 + PAD2) * 384 == (R2 + PAD2) * Third`.
        let mut third_a: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R2, PAD2>> }, Third]> =
            unsafe { third_phased.reshape() };
        zero_lead_at_pe4::<FramedAxis<R2, PAD2>, Pad128, Third>(device, &mut third_a, PAD2 - 128);
        let mut third_b: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R2, PAD2>> }, Third]> =
            HbmTensor::new();
        zero_lead_at_pe4::<FramedAxis<R2, PAD2>, Pad128, Third>(device, &mut third_b, PAD2 - 128);

        {
            let f0: HbmTensor<bf16, Chip, m![R2, Third]> = unsafe {
                run_snake7_framed_pe4::<
                    R2,
                    FramedAxis<R2, PAD2>,
                    Third,
                    ThirdOut,
                    B2U,
                    PAD2,
                    1,
                    B2H1,
                    B2URW,
                >(
                    device,
                    &self.block2.units[0].act1,
                    &self.block2.units[0].conv1,
                    &third_a,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R2,
                FramedAxis<R2, PAD2>,
                FramedAxis<R2, PAD2>,
                Third,
                ThirdOut,
                Tap1,
                B2U,
                PAD2,
            >(
                device,
                &self.block2.units[0].act2,
                &self.block2.units[0].conv2,
                &f0,
                &third_a,
                &mut third_b,
            );
            drop(f0);

            let f1: HbmTensor<bf16, Chip, m![R2, Third]> = unsafe {
                run_snake7_framed_pe4::<
                    R2,
                    FramedAxis<R2, PAD2>,
                    Third,
                    ThirdOut,
                    B2U,
                    PAD2,
                    3,
                    B2H3,
                    B2URW,
                >(
                    device,
                    &self.block2.units[1].act1,
                    &self.block2.units[1].conv1,
                    &third_b,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R2,
                FramedAxis<R2, PAD2>,
                FramedAxis<R2, PAD2>,
                Third,
                ThirdOut,
                Tap1,
                B2U,
                PAD2,
            >(
                device,
                &self.block2.units[1].act2,
                &self.block2.units[1].conv2,
                &f1,
                &third_b,
                &mut third_a,
            );
            drop(f1);

            let f2: HbmTensor<bf16, Chip, m![R2, Third]> = unsafe {
                run_snake7_framed_pe4::<
                    R2,
                    FramedAxis<R2, PAD2>,
                    Third,
                    ThirdOut,
                    B2U,
                    PAD2,
                    9,
                    B2H9,
                    B2URW,
                >(
                    device,
                    &self.block2.units[2].act1,
                    &self.block2.units[2].conv1,
                    &third_a,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R2,
                FramedAxis<R2, PAD2>,
                FramedAxis<R2, PAD2>,
                Third,
                ThirdOut,
                Tap1,
                B2U,
                PAD2,
            >(
                device,
                &self.block2.units[2].act2,
                &self.block2.units[2].conv2,
                &f2,
                &third_a,
                &mut third_b,
            );
            drop(f2);
        }
        drop(third_a);

        // Block 3: split transpose -> 3 `3+3+1` residual units.
        let mut fourth_phased: HbmTensor<
            bf16,
            Chip,
            m![{ Symbol<FramedAxis<R2, PAD3_IN>> }, Phased3],
        > = HbmTensor::new();
        run_snake2_split_framed_pe4::<
            R2,
            FramedAxis<R2, PAD2>,
            FramedAxis<R2, PAD3_IN>,
            Third,
            Phased3,
            Tap2,
            B3T,
            PAD2,
            PAD3_IN,
            B3TRW,
        >(
            device,
            &self.block3.snake,
            &self.block3.transpose,
            &third_b,
            &mut fourth_phased,
        );
        drop(third_b);
        // SAFETY: `(R2 + PAD3_IN) * 768 == (4 * R2 + PAD3) * 192 == (R3 + PAD3) * Fourth`.
        let mut fourth_a: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R3, PAD3>> }, Fourth]> =
            unsafe { fourth_phased.reshape() };
        zero_lead_at_pe4::<FramedAxis<R3, PAD3>, Pad128, Fourth>(device, &mut fourth_a, PAD3 - 128);
        let mut fourth_b: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R3, PAD3>> }, Fourth]> =
            HbmTensor::new();
        zero_lead_at_pe4::<FramedAxis<R3, PAD3>, Pad128, Fourth>(device, &mut fourth_b, PAD3 - 128);

        {
            let f0: HbmTensor<bf16, Chip, m![R3, Fourth]> = unsafe {
                run_snake7_framed_pe4::<
                    R3,
                    FramedAxis<R3, PAD3>,
                    Fourth,
                    FourthOut,
                    B3U,
                    PAD3,
                    1,
                    B3H1,
                    B3URW,
                >(
                    device,
                    &self.block3.units[0].act1,
                    &self.block3.units[0].conv1,
                    &fourth_a,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R3,
                FramedAxis<R3, PAD3>,
                FramedAxis<R3, PAD3>,
                Fourth,
                FourthOut,
                Tap1,
                B3U,
                PAD3,
            >(
                device,
                &self.block3.units[0].act2,
                &self.block3.units[0].conv2,
                &f0,
                &fourth_a,
                &mut fourth_b,
            );
            drop(f0);

            let f1: HbmTensor<bf16, Chip, m![R3, Fourth]> = unsafe {
                run_snake7_framed_pe4::<
                    R3,
                    FramedAxis<R3, PAD3>,
                    Fourth,
                    FourthOut,
                    B3U,
                    PAD3,
                    3,
                    B3H3,
                    B3URW,
                >(
                    device,
                    &self.block3.units[1].act1,
                    &self.block3.units[1].conv1,
                    &fourth_b,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R3,
                FramedAxis<R3, PAD3>,
                FramedAxis<R3, PAD3>,
                Fourth,
                FourthOut,
                Tap1,
                B3U,
                PAD3,
            >(
                device,
                &self.block3.units[1].act2,
                &self.block3.units[1].conv2,
                &f1,
                &fourth_b,
                &mut fourth_a,
            );
            drop(f1);

            let f2: HbmTensor<bf16, Chip, m![R3, Fourth]> = unsafe {
                run_snake7_framed_pe4::<
                    R3,
                    FramedAxis<R3, PAD3>,
                    Fourth,
                    FourthOut,
                    B3U,
                    PAD3,
                    9,
                    B3H9,
                    B3URW,
                >(
                    device,
                    &self.block3.units[2].act1,
                    &self.block3.units[2].conv1,
                    &fourth_a,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R3,
                FramedAxis<R3, PAD3>,
                FramedAxis<R3, PAD3>,
                Fourth,
                FourthOut,
                Tap1,
                B3U,
                PAD3,
            >(
                device,
                &self.block3.units[2].act2,
                &self.block3.units[2].conv2,
                &f2,
                &fourth_a,
                &mut fourth_b,
            );
            drop(f2);
        }
        drop(fourth_a);

        // Block 4: single-TRF transpose -> 3 single-TRF units.
        let mut fifth_phased: HbmTensor<
            bf16,
            Chip,
            m![{ Symbol<FramedAxis<R3, PAD4_IN>> }, Phased4],
        > = HbmTensor::new();
        run_snake2_full_framed_pe4::<
            R3,
            FramedAxis<R3, PAD3>,
            FramedAxis<R3, PAD4_IN>,
            Fourth,
            Phased4,
            B4T,
            PAD3,
            PAD4_IN,
            B4TRW,
        >(
            device,
            &self.block4.snake,
            &self.block4.transpose,
            &fourth_b,
            &mut fifth_phased,
        );
        drop(fourth_b);
        // SAFETY: `(R3 + PAD4_IN) * 288 == (3 * R3 + PAD4) * 96 == (R4 + PAD4) * Fifth`.
        let mut fifth_a: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R4, PAD4>> }, Fifth]> =
            unsafe { fifth_phased.reshape() };
        zero_lead_at_pe4::<FramedAxis<R4, PAD4>, Pad128, Fifth>(device, &mut fifth_a, PAD4 - 128);
        let mut fifth_b: HbmTensor<bf16, Chip, m![{ Symbol<FramedAxis<R4, PAD4_B>> }, Fifth]> =
            HbmTensor::new();
        zero_lead_at_pe4::<FramedAxis<R4, PAD4_B>, Pad128, Fifth>(device, &mut fifth_b, PAD4 - 128);

        {
            let f0: HbmTensor<bf16, Chip, m![R4, Fifth]> = unsafe {
                run_snake7_full_framed_pe4::<
                    R4,
                    FramedAxis<R4, PAD4>,
                    Fifth,
                    FifthOut,
                    B4U,
                    PAD4,
                    1,
                    B4H1,
                    B4URW,
                >(
                    device,
                    &self.block4.units[0].act1,
                    &self.block4.units[0].conv1,
                    &fifth_a,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R4,
                FramedAxis<R4, PAD4>,
                FramedAxis<R4, PAD4_B>,
                Fifth,
                FifthOut,
                Tap1,
                B4U,
                PAD4,
            >(
                device,
                &self.block4.units[0].act2,
                &self.block4.units[0].conv2,
                &f0,
                &fifth_a,
                &mut fifth_b,
            );
            drop(f0);

            let f1: HbmTensor<bf16, Chip, m![R4, Fifth]> = unsafe {
                run_snake7_full_framed_pe4::<
                    R4,
                    FramedAxis<R4, PAD4_B>,
                    Fifth,
                    FifthOut,
                    B4U,
                    PAD4,
                    3,
                    B4H3,
                    B4URW,
                >(
                    device,
                    &self.block4.units[1].act1,
                    &self.block4.units[1].conv1,
                    &fifth_b,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R4,
                FramedAxis<R4, PAD4_B>,
                FramedAxis<R4, PAD4>,
                Fifth,
                FifthOut,
                Tap1,
                B4U,
                PAD4,
            >(
                device,
                &self.block4.units[1].act2,
                &self.block4.units[1].conv2,
                &f1,
                &fifth_b,
                &mut fifth_a,
            );
            drop(f1);

            let f2: HbmTensor<bf16, Chip, m![R4, Fifth]> = unsafe {
                run_snake7_full_framed_pe4::<
                    R4,
                    FramedAxis<R4, PAD4>,
                    Fifth,
                    FifthOut,
                    B4U,
                    PAD4,
                    9,
                    B4H9,
                    B4URW,
                >(
                    device,
                    &self.block4.units[2].act1,
                    &self.block4.units[2].conv1,
                    &fifth_a,
                )
                .reshape()
            };
            run_snake_residual_into_framed_pe4::<
                R4,
                FramedAxis<R4, PAD4>,
                FramedAxis<R4, PAD4_B>,
                Fifth,
                FifthOut,
                Tap1,
                B4U,
                PAD4,
            >(
                device,
                &self.block4.units[2].act2,
                &self.block4.units[2].conv2,
                &f2,
                &fifth_a,
                &mut fifth_b,
            );
            drop(f2);
        }
        drop(fifth_a);

        // Final SnakeBeta -> 7-tap 1-ch conv -> [-1, 1] clamp.
        run_output_framed_pe4::<ROut, FramedAxis<R4, PAD4_B>, Fifth, PAD4, OUT_WAVE>(
            device,
            self.snake,
            self.output_head,
            &fifth_b,
        )
    }
}

/// The decoder past its transformer: `upsample`, then `decoder`'s convolution, blocks, SnakeBeta
/// and last convolution, with the framed buffers a launch's convolutions read.
pub struct Waveform {
    pub upsample: [Upsample; 2],
    pub conv: CausalConv<Latent, First, Tap7>,
    pub block1:
        Block<[Biased<First, Phased1>; 2], Second, First, CausalConv7Full<Second, SecondOut>>,
    /// 4-PE packed 4-quarter `block1.transpose` (populated only when loading for 4-PE).
    pub block1_transpose_pe4: Option<[CausalConv<First, FirstOut, Tap2>; 4]>,
    pub block2:
        Block<CausalConv<Second, Phased2, Tap2>, Third, Second, CausalConv7<Third, ThirdOut>>,
    pub block3:
        Block<CausalConv<Third, Phased3, Tap2>, Fourth, Third, CausalConv7<Fourth, FourthOut>>,
    pub block4:
        Block<CausalConv2Full<Fourth, Phased4>, Fifth, Fourth, CausalConv7Full<Fifth, FifthOut>>,
    /// Final SnakeBeta over `Fifth = 96` channels, fused into [`OutputSnakeConv7Clamp`].
    pub snake: Snake<Fifth>,
    /// Fused 7-tap 1-channel waveform projection (`[8, 14, 96]` = 21.5 KB TRF).
    pub output_head: OutputConv7<Fifth>,
    pub framed: Framed,
}

/// Buffers of [`LEAD`] zero rows, then a signal's rows, by its rows and channels; the last
/// convolution's holds a [`BLOCK`] of zero rows before its input and zero rows past it.
/// Residual stages hold ping-pong pairs (`second`/`second_b`, ..., `fifth`/`fifth_b`) so
/// `UnitTail` and `block.transpose` write directly into the next unit's framed buffer with zero
/// `place[64]` copies.
#[derive(DeviceSend)]
pub struct Framed {
    pub twice: HbmBuffer,
    pub latents: HbmBuffer,
    pub conv0: HbmBuffer,
    pub first: HbmBuffer,
    pub second: HbmBuffer,
    pub second_b: HbmBuffer,
    pub third: HbmBuffer,
    pub third_b: HbmBuffer,
    pub fourth: HbmBuffer,
    pub fourth_b: HbmBuffer,
    pub fifth: HbmBuffer,
    pub fifth_b: HbmBuffer,
}

/// Channels the checkpoint stores of each block's output, past the decoder's first convolution.
const STORED: [usize; 5] = [1536, 768, 384, 192, 96];

/// Each block's rate: the stride of its transposed convolution.
pub const RATES: [usize; 4] = [8, 5, 4, 3];

/// The decoder under `decoder`, its quantizer, first convolution and transformer, and the encoder
/// ignored.
impl<'a> Load<&'a Checkpoint> for Waveform {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.ignore("encoder");
            cx.field("", "decoder", |cx| {
                for ignored in ["quantizer", "pre_conv", "pre_transformer"] {
                    cx.ignore(ignored);
                }
                Self::read(cx, from)
            })
        })
    }
}

/// The speech decoder: the front, then the waveform, under `decoder`; the encoder ignored.
pub struct Codec {
    pub front: Front,
    pub waveform: Waveform,
}

/// vLLM-Omni's `Qwen3TTSCode2Wav`, served from a whole Qwen3-TTS checkpoint: the decoder of the 12
/// Hz speech tokenizer its `speech_tokenizer` folder holds, read strictly from that folder.
pub struct Code2Wav(pub Codec);

/// What a Qwen3-TTS config declares of its speech tokenizer; deserializing checks the values, which
/// nothing reads after.
#[derive(Deserialize)]
#[allow(dead_code)]
struct Code2WavHf {
    model_type: Literal<"qwen3_tts">,
    tokenizer_type: Literal<"qwen3_tts_tokenizer_12hz">,
}

/// The 12 Hz tokenizer of every Qwen3-TTS size; the checkpoint's root is the scope, as the folder
/// lies beside its tensors.
impl Implements for Code2Wav {
    const SIZE: &'static str = "12Hz";
    const CLASS: Class = Class {
        family: "qwen3_tts",
        name: "Code2Wav",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        config::parse::<Code2WavHf>(source.config()).map_err(|error| {
            let (name, reason) = ("config.json".into(), error.to_string());
            match error.kind() {
                std::io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
                _ => LoadError::InvalidData { name, reason },
            }
        })?;
        Ok("")
    }
}

/// The decoder in the checkpoint's `speech_tokenizer` folder, strictly; the root's tensors are the
/// talker's and the speaker encoder's.
impl<'a> Load<&'a Checkpoint> for Code2Wav {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let folder = from
            .folder("speech_tokenizer")
            .map_err(|error| LoadError::InvalidData {
                name: "speech_tokenizer".into(),
                reason: error.to_string(),
            })?;
        Codec::load(context, &folder).map(Self)
    }
}

impl<'a> Load<&'a Checkpoint> for Codec {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            cx.ignore("encoder");
            cx.field("", "decoder", |cx| {
                Ok(Self {
                    front: Front::read(cx, from)?,
                    waveform: Waveform::read(cx, from)?,
                })
            })
        })
    }
}

impl Waveform {
    fn read(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let latent = Latent::SIZE;
        let upsample = [
            Upsample::read(cx, from, "0")?,
            Upsample::read(cx, from, "1")?,
        ];
        let (weight, bias) = (
            floats(
                cx,
                from,
                "decoder.0.conv.weight",
                &[STORED[0], latent, TAPS],
            )?,
            floats(cx, from, "decoder.0.conv.bias", &[STORED[0]])?,
        );
        let conv = CausalConv::<Latent, First, Tap7>::pack(
            cx,
            |out, tap, input| weight[(out * latent + input) * TAPS + tap],
            |out| bias[out],
        )?;
        let (block1, block1_transpose_pe4) = Block::<
            [Biased<First, Phased1>; 2],
            Second,
            First,
            CausalConv7Full<Second, SecondOut>,
        >::read_affine_full(cx, from, 1)?;
        let block2 = Block::<
            CausalConv<Second, Phased2, Tap2>,
            Third,
            Second,
            CausalConv7<Third, ThirdOut>,
        >::read_causal(cx, from, 2)?;
        let block3 = Block::<
            CausalConv<Third, Phased3, Tap2>,
            Fourth,
            Third,
            CausalConv7<Fourth, FourthOut>,
        >::read_causal(cx, from, 3)?;
        let block4 = Block::<
            CausalConv2Full<Fourth, Phased4>,
            Fifth,
            Fourth,
            CausalConv7Full<Fifth, FifthOut>,
        >::read_causal_full(cx, from, 4)?;
        let snake = snake::<Fifth>(cx, from, "decoder.5", STORED[4], Fifth::SIZE)?;
        let stored = STORED[4];
        let (weight, bias) = (
            floats(cx, from, "decoder.6.conv.weight", &[1, stored, TAPS])?,
            floats(cx, from, "decoder.6.conv.bias", &[1])?,
        );
        let output_head = OutputConv7::<Fifth>::pack(
            cx,
            |tap, channel| {
                if channel < stored {
                    weight[channel * TAPS + tap]
                } else {
                    0.0
                }
            },
            bias[0],
        )?;
        let framed = Framed::read(cx)?;
        Ok(Self {
            upsample,
            conv,
            block1,
            block1_transpose_pe4,
            block2,
            block3,
            block4,
            snake,
            output_head,
            framed,
        })
    }
}

impl Upsample {
    /// `upsample.{at}`: the transposed convolution `0`, then the block `1`.
    fn read(cx: &mut Context<'_>, from: &Checkpoint, at: &str) -> Result<Self, LoadError> {
        let latent = Latent::SIZE;
        let at = format!("upsample.{at}");
        let weight = floats(
            cx,
            from,
            &format!("{at}.0.conv.weight"),
            &[latent, latent, 2],
        )?;
        let bias = floats(cx, from, &format!("{at}.0.conv.bias"), &[latent])?;
        // Phase `p` of output channel `o` is column `p * 1024 + o`; the stored weight is
        // `[input, output, tap]`, its tap the phase.
        let transpose = CausalConv::<Latent, Phases, Tap1>::pack(
            cx,
            |out, _, input| {
                let (phase, out) = (out / latent, out % latent);
                weight[(input * latent + out) * 2 + phase]
            },
            |out| bias[out % latent],
        )?;
        let block = ConvNeXt::read(cx, from, &format!("{at}.1"))?;
        Ok(Self { transpose, block })
    }
}

impl ConvNeXt {
    fn read(cx: &mut Context<'_>, from: &Checkpoint, at: &str) -> Result<Self, LoadError> {
        let (latent, expanded) = (Latent::SIZE, Expanded::SIZE);
        let weight = floats(
            cx,
            from,
            &format!("{at}.dwconv.conv.weight"),
            &[latent, 1, TAPS],
        )?;
        let bias = floats(cx, from, &format!("{at}.dwconv.conv.bias"), &[latent])?;
        let mut dw_weight = Vec::with_capacity(TAPS);
        for tap in 0..TAPS {
            let values: Vec<bf16> = (0..latent)
                .map(|c| bf16::from_f32(weight[c * TAPS + tap]))
                .collect();
            dw_weight.push(HbmTensor::load(
                cx,
                HostTensor::<bf16, m![Latent]>::from_vec(values),
            )?);
        }
        let dw_weight: [HbmTensor<bf16, Chip, m![Latent]>; TAPS] = dw_weight
            .try_into()
            .unwrap_or_else(|_| unreachable!("TAPS depthwise weights"));
        let dw_bias = HbmTensor::load(cx, HostTensor::<f32, m![Latent]>::from_vec(bias))?;
        let scale = floats(cx, from, &format!("{at}.norm.weight"), &[latent])?;
        let offset = floats(cx, from, &format!("{at}.norm.bias"), &[latent])?;
        let vector = |values: &[f32]| {
            HostTensor::<bf16, m![Latent]>::from_vec(
                values
                    .iter()
                    .map(|&value| bf16::from_f32(value))
                    .collect::<Vec<_>>(),
            )
        };
        let norm_weight = HbmTensor::load(cx, vector(&scale))?;
        let norm_bias = HbmTensor::load(cx, vector(&offset))?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.pwconv1.weight"),
            &[expanded, latent],
        )?;
        let bias = floats(cx, from, &format!("{at}.pwconv1.bias"), &[expanded])?;
        let pwconv1 = CausalConv::<Latent, Expanded, Tap1>::pack(
            cx,
            |out, _, input| weight[out * latent + input],
            |out| bias[out],
        )?;
        let gamma = floats(cx, from, &format!("{at}.gamma"), &[latent])?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.pwconv2.weight"),
            &[latent, expanded],
        )?;
        let bias = floats(cx, from, &format!("{at}.pwconv2.bias"), &[latent])?;
        let pwconv2 = CausalConv::<Expanded, Latent, Tap1>::pack(
            cx,
            |out, _, input| 0.5 * gamma[out] * weight[out * expanded + input],
            |out| gamma[out] * bias[out],
        )?;
        Ok(Self {
            dw_weight,
            dw_bias,
            norm_weight,
            norm_bias,
            pwconv1,
            pwconv2,
        })
    }
}

impl<C: Twin> Block<(), C> {
    fn read_units(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        at: &str,
    ) -> Result<[Unit<C, CausalConv7<C, C::Out>>; 3], LoadError> {
        Ok([
            Unit::<C, CausalConv7<C, C::Out>>::read(cx, from, &format!("{at}.2"))?,
            Unit::<C, CausalConv7<C, C::Out>>::read(cx, from, &format!("{at}.3"))?,
            Unit::<C, CausalConv7<C, C::Out>>::read(cx, from, &format!("{at}.4"))?,
        ])
    }

    fn read_units_full(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        at: &str,
    ) -> Result<[Unit<C, CausalConv7Full<C, C::Out>>; 3], LoadError> {
        Ok([
            Unit::<C, CausalConv7Full<C, C::Out>>::read_full(cx, from, &format!("{at}.2"))?,
            Unit::<C, CausalConv7Full<C, C::Out>>::read_full(cx, from, &format!("{at}.3"))?,
            Unit::<C, CausalConv7Full<C, C::Out>>::read_full(cx, from, &format!("{at}.4"))?,
        ])
    }
}

impl<In: AxisName, P: AxisName, C: Twin>
    Block<[Biased<In, P>; 2], C, In, CausalConv7Full<C, C::Out>>
{
    /// `decoder.1` with an affine 2-tap transposed convolution and single-TRF 7-tap units,
    /// plus 4-quarter packed `CausalConv` weights when loading for 4-PE.
    fn read_affine_full(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        at: usize,
    ) -> Result<(Self, Option<[CausalConv<First, FirstOut, Tap2>; 4]>), LoadError> {
        let (inputs, outputs, rate) = (STORED[at - 1], STORED[at], RATES[at - 1]);
        assert_eq!(
            (In::SIZE, C::SIZE, P::SIZE),
            (inputs, outputs, rate * outputs)
        );
        let prefix = format!("decoder.{at}.block");
        let snake = snake::<In>(cx, from, &format!("{prefix}.0"), inputs, inputs)?;
        let width = 2 * rate;
        let weight = floats(
            cx,
            from,
            &format!("{prefix}.1.conv.weight"),
            &[inputs, outputs, width],
        )?;
        let bias = floats(cx, from, &format!("{prefix}.1.conv.bias"), &[outputs])?;
        let tap = |input: usize, out: usize, half: usize, phase: usize| {
            weight[(input * outputs + out) * width + half * rate + phase]
        };
        let [own] = taps::<1, In, P>(
            cx,
            |_, out, input| Some(tap(input, out % outputs, 0, out / outputs)),
            |out| Some(bias[out % outputs]),
        )?;
        let [before] = taps::<1, In, P>(
            cx,
            |_, out, input| Some(tap(input, out % outputs, 1, out / outputs)),
            |_| None,
        )?;
        let pe4_quarters = if cx.is_pe4() {
            assert_eq!((inputs, P::SIZE), (First::SIZE, 4 * FirstOut::SIZE));
            let mut qs = Vec::with_capacity(4);
            for q in 0..4 {
                let q_base = q * FirstOut::SIZE;
                qs.push(CausalConv::<First, FirstOut, Tap2>::pack(
                    cx,
                    |out, tap_idx, c| {
                        let global_out = q_base + out;
                        let (phase, o) = (global_out / outputs, global_out % outputs);
                        let half = 1 - tap_idx;
                        weight[(c * outputs + o) * width + half * rate + phase]
                    },
                    |out| bias[(q_base + out) % outputs],
                )?);
            }
            Some(
                qs.try_into()
                    .unwrap_or_else(|_| unreachable!("four quarters")),
            )
        } else {
            None
        };
        let units = Block::<(), C>::read_units_full(cx, from, &prefix)?;
        Ok((
            Self {
                snake,
                transpose: [own, before],
                units,
            },
            pe4_quarters,
        ))
    }
}

impl<In: AxisName, P: AxisName, C: Twin>
    Block<CausalConv<In, P, Tap2>, C, In, CausalConv7<C, C::Out>>
{
    /// `decoder.2` / `decoder.3` with un-replicated `Snake<In>` fused into split 2-tap transpose
    /// and `3+3+1` residual units preserving full `OutBlock = 192` store contiguity.
    fn read_causal(cx: &mut Context<'_>, from: &Checkpoint, at: usize) -> Result<Self, LoadError> {
        let (inputs, outputs, rate) = (STORED[at - 1], STORED[at], RATES[at - 1]);
        assert_eq!(
            (In::SIZE, C::SIZE, P::SIZE),
            (inputs, outputs, rate * outputs)
        );
        let prefix = format!("decoder.{at}.block");
        let snake = snake::<In>(cx, from, &format!("{prefix}.0"), inputs, inputs)?;
        let width = 2 * rate;
        let weight = floats(
            cx,
            from,
            &format!("{prefix}.1.conv.weight"),
            &[inputs, outputs, width],
        )?;
        let bias = floats(cx, from, &format!("{prefix}.1.conv.bias"), &[outputs])?;
        // Tap 0 reads row `r - 1` (half = 1, kernel indices `rate..2*rate`); tap 1 reads row `r`
        // (half = 0, kernel indices `0..rate`).
        let transpose = CausalConv::<In, P, Tap2>::pack(
            cx,
            |out, tap_idx, c| {
                let (phase, o) = (out / outputs, out % outputs);
                let half = 1 - tap_idx;
                weight[(c * outputs + o) * width + half * rate + phase]
            },
            |out| bias[out % outputs],
        )?;
        let units = Block::<(), C>::read_units(cx, from, &prefix)?;
        Ok(Self {
            snake,
            transpose,
            units,
        })
    }
}

impl<In: AxisName, P: AxisName, C: Twin>
    Block<CausalConv2Full<In, P>, C, In, CausalConv7Full<C, C::Out>>
{
    /// `decoder.4` with un-replicated `Snake<In>` fused into single-TRF 2-tap transpose and
    /// single-TRF 7-tap residual units (both keeping `Blocks = 1` contiguous stores).
    fn read_causal_full(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        at: usize,
    ) -> Result<Self, LoadError> {
        let (inputs, outputs, rate) = (STORED[at - 1], STORED[at], RATES[at - 1]);
        assert_eq!(
            (In::SIZE, C::SIZE, P::SIZE),
            (inputs, outputs, rate * outputs)
        );
        let prefix = format!("decoder.{at}.block");
        let snake = snake::<In>(cx, from, &format!("{prefix}.0"), inputs, inputs)?;
        let width = 2 * rate;
        let weight = floats(
            cx,
            from,
            &format!("{prefix}.1.conv.weight"),
            &[inputs, outputs, width],
        )?;
        let bias = floats(cx, from, &format!("{prefix}.1.conv.bias"), &[outputs])?;
        let transpose = CausalConv2Full::<In, P>::pack(
            cx,
            |out, tap_idx, c| {
                let (phase, o) = (out / outputs, out % outputs);
                let half = 1 - tap_idx;
                weight[(c * outputs + o) * width + half * rate + phase]
            },
            |out| bias[out % outputs],
        )?;
        let units = Block::<(), C>::read_units_full(cx, from, &prefix)?;
        Ok(Self {
            snake,
            transpose,
            units,
        })
    }
}

impl<C: Twin> Unit<C, CausalConv7<C, C::Out>> {
    fn read(cx: &mut Context<'_>, from: &Checkpoint, at: &str) -> Result<Self, LoadError> {
        let channels = C::SIZE;
        let act1 = snake::<C>(cx, from, &format!("{at}.act1"), channels, channels)?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.conv1.conv.weight"),
            &[channels, channels, TAPS],
        )?;
        let bias = floats(cx, from, &format!("{at}.conv1.conv.bias"), &[channels])?;
        let conv1 = CausalConv7::<C, C::Out>::pack(
            cx,
            |o, k, c| weight[(o * channels + c) * TAPS + k],
            |o| bias[o],
        )?;
        let act2 = snake::<C>(cx, from, &format!("{at}.act2"), channels, channels)?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.conv2.conv.weight"),
            &[channels, channels, 1],
        )?;
        let bias = floats(cx, from, &format!("{at}.conv2.conv.bias"), &[channels])?;
        let conv2 = CausalConv::<C, C::Out, Tap1>::pack(
            cx,
            |o, _, c| weight[o * channels + c],
            |o| bias[o],
        )?;
        Ok(Self {
            act1,
            conv1,
            act2,
            conv2,
        })
    }
}

impl<C: Twin> Unit<C, CausalConv7Full<C, C::Out>> {
    fn read_full(cx: &mut Context<'_>, from: &Checkpoint, at: &str) -> Result<Self, LoadError> {
        let channels = C::SIZE;
        let act1 = snake::<C>(cx, from, &format!("{at}.act1"), channels, channels)?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.conv1.conv.weight"),
            &[channels, channels, TAPS],
        )?;
        let bias = floats(cx, from, &format!("{at}.conv1.conv.bias"), &[channels])?;
        let conv1 = CausalConv7Full::<C, C::Out>::pack(
            cx,
            |o, k, c| weight[(o * channels + c) * TAPS + k],
            |o| bias[o],
        )?;
        let act2 = snake::<C>(cx, from, &format!("{at}.act2"), channels, channels)?;
        let weight = floats(
            cx,
            from,
            &format!("{at}.conv2.conv.weight"),
            &[channels, channels, 1],
        )?;
        let bias = floats(cx, from, &format!("{at}.conv2.conv.bias"), &[channels])?;
        let conv2 = CausalConv::<C, C::Out, Tap1>::pack(
            cx,
            |o, _, c| weight[o * channels + c],
            |o| bias[o],
        )?;
        Ok(Self {
            act1,
            conv1,
            act2,
            conv2,
        })
    }
}

impl Framed {
    /// Each buffer zero: [`LEAD`] rows and a 64-frame (2x32 batched) waveform signal's rows (or
    /// 128-frame front rows for `twice`, `latents`, and `conv0`); `output` holds [`BLOCK`] zero
    /// rows before and tail zero rows past the 960 live blocks (`Blocks64 = 1024`).
    fn read(cx: &mut Context<'_>) -> Result<Self, LoadError> {
        Ok(Self {
            twice: zeros::<axis::Rows<{ LEAD + 256 }>, Latent>(cx)?,
            latents: zeros::<axis::Rows<{ LEAD + 512 }>, Latent>(cx)?,
            conv0: zeros::<axis::Rows<{ LEAD + 512 }>, Latent>(cx)?,
            first: zeros::<axis::Rows<{ LEAD + 256 }>, First>(cx)?,
            second: zeros::<axis::Rows<{ LEAD + 2048 }>, Second>(cx)?,
            second_b: zeros::<axis::Rows<{ LEAD + 2048 }>, Second>(cx)?,
            third: zeros::<axis::Rows<{ LEAD + 10240 }>, Third>(cx)?,
            third_b: zeros::<axis::Rows<{ LEAD + 10240 }>, Third>(cx)?,
            fourth: zeros::<axis::Rows<{ LEAD + 40960 }>, Fourth>(cx)?,
            fourth_b: zeros::<axis::Rows<{ LEAD + 40960 }>, Fourth>(cx)?,
            fifth: zeros::<axis::Rows<{ LEAD + 122880 }>, Fifth>(cx)?,
            fifth_b: zeros::<axis::Rows<{ LEAD + 122880 }>, Fifth>(cx)?,
        })
    }
}

/// `R` zero rows of `W` BF16 channels.
pub(super) fn zeros<R: AxisName, W: AxisName>(
    cx: &mut Context<'_>,
) -> Result<HbmBuffer, LoadError> {
    let zeros = vec![bf16::from_f32(0.0); R::SIZE * W::SIZE];
    let tensor: HbmTensor<bf16, Chip, m![R, W]> =
        HbmTensor::load(cx, HostTensor::<bf16, m![R, W]>::from_vec(zeros))?;
    Ok(tensor.into_buffer())
}

/// The FP32 values of the tensor at the dotted `path` below the current name.
pub(super) fn floats(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    path: &str,
    shape: &[usize],
) -> Result<Vec<f32>, LoadError> {
    fn below(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        path: &[&str],
        shape: &[usize],
    ) -> Result<Vec<f32>, LoadError> {
        match path {
            [] => cx.floats(from, shape),
            [first, rest @ ..] => cx.field(first, first, |cx| below(cx, from, rest, shape)),
        }
    }
    below(cx, from, &path.split('.').collect::<Vec<_>>(), shape)
}

/// SnakeBeta's periodic term from the log-scale `alpha` and `beta` of `stored` channels at `path`,
/// over rows whose features are phases of `channels` each; the term of a channel past the stored
/// ones is zero.
fn snake<W: AxisName>(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    path: &str,
    stored: usize,
    channels: usize,
) -> Result<Snake<W>, LoadError> {
    let alpha = floats(cx, from, &format!("{path}.alpha"), &[stored])?;
    let beta = floats(cx, from, &format!("{path}.beta"), &[stored])?;
    // Feature `f` of a row of phases is channel `f mod channels` of its sample.
    let scale = |feature: usize| match feature % channels {
        channel if channel < stored => (0.5 / (f64::from(beta[channel]).exp() + 1e-9)) as f32,
        _ => 0.0,
    };
    let frequency = |feature: usize| match feature % channels {
        channel if channel < stored => (f64::from(alpha[channel]).exp() / PI) as f32,
        _ => 0.0,
    };
    let mut vector = |value: &dyn Fn(usize) -> f32| {
        let values: Vec<f32> = (0..W::SIZE).map(value).collect();
        HbmTensor::load(cx, HostTensor::<f32, m![W]>::from_vec(values))
    };
    Ok(Periodic {
        frequency: vector(&frequency)?,
        scale: vector(&scale)?,
        weight: vector(&|channel| -scale(channel))?,
    })
}

/// `N` projections of `In` into `Out`, one a tap: tap `t`'s coefficient of output `out` and input
/// `in` is `weight(t, out, in)`, zero where it gives none; the first tap's bias is `bias`.
pub(super) fn taps<const N: usize, In: AxisName, Out: AxisName>(
    cx: &mut Context<'_>,
    weight: impl Fn(usize, usize, usize) -> Option<f32>,
    bias: impl Fn(usize) -> Option<f32>,
) -> Result<[Biased<In, Out>; N], LoadError> {
    let mut taps = Vec::with_capacity(N);
    for tap in 0..N {
        let coefficients: Vec<bf16> = (0..Out::SIZE * In::SIZE)
            .map(|at| bf16::from_f32(weight(tap, at / In::SIZE, at % In::SIZE).unwrap_or(0.0)))
            .collect();
        let offsets: Vec<f32> = (0..Out::SIZE)
            .map(|out| match tap {
                0 => bias(out).unwrap_or(0.0),
                _ => 0.0,
            })
            .collect();
        let weight = HbmTensor::load(cx, HostTensor::<bf16, m![Out, In]>::from_vec(coefficients))?;
        let bias = HbmTensor::load(cx, HostTensor::<f32, m![Out]>::from_vec(offsets))?;
        taps.push(Affine::new(weight, bias));
    }
    Ok(taps
        .try_into()
        .unwrap_or_else(|_| unreachable!("one projection a tap")))
}
