//! Qwen3-TTS's speech decoder on the device, `Qwen3TTSTokenizerV2Decoder` of the 12 Hz speech
//! tokenizer in the checkpoint's `speech_tokenizer` folder: a launch's codec frames through the
//! [`front`] into latent rows, then past the transformer into 24 kHz samples.
//!
//! - On 8-PE (`!cx.is_pe4()`), [`WaveformBackend::Base`] loads PR #99's baseline weights
//!   (`Convolution`, `SnakeBeta`, `OutputHead`).
//! - On 4-PE (`cx.is_pe4()`), [`WaveformBackend::Pe4`] loads packed [`CausalConv`] weights and
//!   fuses the entire decoder past `conv0` into a single [`WaveformSpanPe4`] device launch.

use core::f64::consts::PI;

use furiosa_opt_std::prelude::*;
use serde::Deserialize;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::models::config::{self, Literal};
use crate::models::{Class, Implements};
use crate::ops::linear::Affine;
use crate::ops::pointwise::snake::Periodic;
use crate::tensor::axis;
use crate::tensor::parallel::Chip;

pub use base::{
    BaseNorm, BlockBase, ConvNeXtBase, Convolution, OutputHead, SnakeBeta, UnitBase, UpsampleBase,
    WaveformBase,
};
pub use causal::{
    CausalConv, CausalConv2Full, CausalConv7, CausalConv7Full, CausalDense1, CausalDense1Gelu2x,
    CausalDense1Residual, CausalDense1SwiGlu, CausalLaunch, ClusterOf, FramedAxis, OutputConv7,
    PackedWeight,
};
pub use front::{
    Front, FrontBackend, FrontBase, FrontPe4, PreTransformer32Pe4, PreTransformer64PackedPe4,
    PreTransformerPackedPe4, QuantizeLaunch32Pe4, QuantizeLaunch64Pe4, QuantizeLaunchPe4,
};
pub use upsample::{ConvNeXtPe4, Upsample, UpsamplePe4, UpsamplePe4Weights};
pub use waveform::{
    Block, Framed, Unit, Waveform, WaveformBackend, WaveformPe4, WaveformSpan6Pe4,
    WaveformSpan8Pe4, WaveformSpan16Pe4, WaveformSpan24Pe4, WaveformSpan32Pe4, WaveformSpan48Pe4,
    WaveformSpan64Pe4, WaveformSpan80Pe4, WaveformSpan96Pe4, WaveformSpanPe4,
};

pub mod base;
pub mod causal;
pub mod encoder;
pub mod front;
pub mod upsample;
pub mod waveform;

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
    // PR #99 8-PE baseline 128-aligned / phased axes:
    FourthBase = 256,
    FifthBase = 128,
    Third2 = 768,
    Fourth4 = 1024,
    Fifth16 = 2048,
    WindowBase = 16384,
    Wide2 = 1920,
    Wide3 = 2048,
    Wide4 = 1536,
    Wide2Out = 1920,
    Wide3Out = 2048,
    Wide4Out = 1536,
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

/// A channel axis and its twin of the same size.
pub trait Twin: AxisName {
    type Out: AxisName;
}

macro_rules! impl_twin {
    ($($a:ty => $b:ty),* $(,)?) => {
        $(impl Twin for $a { type Out = $b; })*
    };
}

impl_twin!(
    Latent => LatentOut,
    Second => SecondOut,
    Third => ThirdOut,
    Fourth => FourthOut,
    Fifth => FifthOut,
    Wide2 => Wide2Out,
    Wide3 => Wide3Out,
    Wide4 => Wide4Out,
);

/// PR #99 baseline phased row trait for 128-frame 8-PE residual units.
pub trait Phased: Twin {
    const PHASES: usize;
    type Rows: AxisName;
}

impl Phased for Second {
    const PHASES: usize = 1;
    type Rows = axis::Rows<4096>;
}
impl Phased for Wide2 {
    const PHASES: usize = 5;
    type Rows = axis::Rows<4096>;
}
impl Phased for Wide3 {
    const PHASES: usize = 8;
    type Rows = axis::Rows<10240>;
}
impl Phased for Wide4 {
    const PHASES: usize = 12;
    type Rows = axis::Rows<20480>;
}

/// Codec frames a front-end launch holds.
pub const FRAMES: usize = 128;
pub const FRAMES64: usize = 64;
pub const FRAMES32: usize = 32;

/// Waveform spans supported by single-launch 4-PE [`WaveformSpanPe4`].
pub const SPAN6: usize = 6;
pub const SPAN8: usize = 8;
pub const SPAN16: usize = 16;
pub const SPAN24: usize = 24;
pub const SPAN: usize = 32;
pub const SPAN48: usize = 48;
pub const SPAN64: usize = 64;
pub const SPAN80: usize = 80;
pub const SPAN96: usize = 96;

/// Upsample spans (`[UP_SPAN, Latent] -> [UP_SPAN * 4, First]`).
pub const UP_SPAN16: usize = 16;
pub const UP_SPAN32: usize = 32;
pub const UP_SPAN: usize = 64;
pub const UP_SPAN80: usize = 80;
pub const HALO_UP: usize = 12;
pub const HALO: usize = 4;

/// Samples per codec frame (24 kHz / 12.5 Hz).
pub const SAMPLES: usize = 1920;

/// Leading zero rows in framed buffers.
pub const LEAD: usize = 80;
pub const BASE_LEAD: usize = 64;
pub const BASE_LEADS: [usize; 4] = [64, 60, 64, 72];
pub const BLOCK: usize = 128;
pub const TAPS: usize = 7;
pub const DILATIONS: [usize; 3] = [1, 3, 9];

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

// PR #99 baseline 128-frame row axes:
pub type BaseRows1 = axis::Rows<4096>;
pub type BaseRows2 = axis::Rows<20480>;
pub type BaseRows3 = axis::Rows<81920>;
pub type BaseRows4 = axis::Rows<245760>;
pub type BaseBlocks = axis::Rows<2048>;

// 4-PE waveform span row axes:
pub type Latents6 = axis::Rows<24>;
pub type Rows1_6 = axis::Rows<192>;
pub type Rows2_6 = axis::Rows<960>;
pub type Rows3_6 = axis::Rows<3840>;
pub type Rows4_6 = axis::Rows<11520>;

pub type Latents8 = axis::Rows<32>;
pub type Rows1_8 = axis::Rows<256>;
pub type Rows2_8 = axis::Rows<1280>;
pub type Rows3_8 = axis::Rows<5120>;
pub type Rows4_8 = axis::Rows<15360>;

pub type Latents16 = axis::Rows<64>;
pub type Rows1_16 = axis::Rows<512>;
pub type Rows2_16 = axis::Rows<2560>;
pub type Rows3_16 = axis::Rows<10240>;
pub type Rows4_16 = axis::Rows<30720>;

pub type Latents24 = axis::Rows<96>;
pub type Rows1_24 = axis::Rows<768>;
pub type Rows2_24 = axis::Rows<3840>;
pub type Rows3_24 = axis::Rows<15360>;
pub type Rows4_24 = axis::Rows<46080>;

pub type Latents32 = axis::Rows<128>;
pub type Rows1 = axis::Rows<1024>;
pub type Rows2 = axis::Rows<5120>;
pub type Rows3 = axis::Rows<20480>;
pub type Rows4 = axis::Rows<61440>;

pub type Latents48 = axis::Rows<192>;
pub type Rows1_48 = axis::Rows<1536>;
pub type Rows2_48 = axis::Rows<7680>;
pub type Rows3_48 = axis::Rows<30720>;
pub type Rows4_48 = axis::Rows<92160>;

pub type Rows1_64 = axis::Rows<2048>;
pub type Rows2_64 = axis::Rows<10240>;
pub type Rows3_64 = axis::Rows<40960>;
pub type Rows4_64 = axis::Rows<122880>;

pub type Rows1_80 = axis::Rows<2560>;
pub type Rows2_80 = axis::Rows<12800>;
pub type Rows3_80 = axis::Rows<51200>;
pub type Rows4_80 = axis::Rows<153600>;

pub type Latents96 = axis::Rows<384>;
pub type Rows1_96 = axis::Rows<3072>;
pub type Rows2_96 = axis::Rows<15360>;
pub type Rows3_96 = axis::Rows<61440>;
pub type Rows4_96 = axis::Rows<184320>;

/// An affine projection of `In` into `Out`, BF16 weight and FP32 bias.
pub type Biased<In, Out> =
    Affine<HbmTensor<bf16, Chip, m![Out, In]>, HbmTensor<f32, Chip, m![Out]>>;

/// SnakeBeta's periodic term over `W` channels.
pub type Snake<W> = Periodic<W, Chip>;

/// Seven tap projections of a causal convolution.
pub type Taps<In, Out> = [Biased<In, Out>; TAPS];

// ---------------------------------------------------------------------------
// PR #99 baseline ops (Convolution, SnakeBeta, OutputHead)

const STORED: [usize; 5] = [1536, 768, 384, 192, 96];

/// Each block's rate: the stride of its transposed convolution.
pub const RATES: [usize; 4] = [8, 5, 4, 3];

/// The speech decoder: the front, then the waveform, under `decoder`.
pub struct Codec {
    pub front: Front,
    pub waveform: Waveform,
}

/// vLLM-Omni's `Qwen3TTSCode2Wav`, served from a whole Qwen3-TTS checkpoint.
pub struct Code2Wav(pub Codec);

#[derive(Deserialize)]
#[allow(dead_code)]
struct Code2WavHf {
    model_type: Literal<"qwen3_tts">,
    tokenizer_type: Literal<"qwen3_tts_tokenizer_12hz">,
}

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
                let front = Front::read(cx, from)?;
                let waveform = Waveform::read(cx, from)?;
                Ok(Self { front, waveform })
            })
        })
    }
}

// ---------------------------------------------------------------------------
// Loaders

pub const fn row_taps(phases: usize, dilation: usize) -> usize {
    match phases {
        1 => TAPS,
        _ => ((TAPS - 1) * dilation).div_ceil(phases) + 1,
    }
}

pub const fn row_dilation(phases: usize, dilation: usize) -> usize {
    match phases {
        1 => dilation,
        _ => 1,
    }
}

pub(super) fn zeros<R: AxisName, W: AxisName>(
    cx: &mut Context<'_>,
) -> Result<HbmBuffer, LoadError> {
    let tensor: HbmTensor<bf16, Chip, m![R, W]> = HbmTensor::load(
        cx,
        HostTensor::<bf16, m![R, W]>::from_vec(vec![bf16::from_f32(0.0); R::SIZE * W::SIZE]),
    )?;
    Ok(tensor.into_buffer())
}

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

fn snake<W: AxisName>(
    cx: &mut Context<'_>,
    from: &Checkpoint,
    path: &str,
    stored: usize,
    channels: usize,
) -> Result<Snake<W>, LoadError> {
    let alpha = floats(cx, from, &format!("{path}.alpha"), &[stored])?;
    let beta = floats(cx, from, &format!("{path}.beta"), &[stored])?;
    let scale = |feature: usize| match feature % channels {
        ch if ch < stored => (0.5 / (f64::from(beta[ch]).exp() + 1e-9)) as f32,
        _ => 0.0,
    };
    let frequency = |feature: usize| match feature % channels {
        ch if ch < stored => (f64::from(alpha[ch]).exp() / PI) as f32,
        _ => 0.0,
    };
    let mut vector = |f: &dyn Fn(usize) -> f32| {
        HbmTensor::load(
            cx,
            HostTensor::<f32, m![W]>::from_vec((0..W::SIZE).map(f).collect::<Vec<_>>()),
        )
    };
    Ok(Periodic {
        frequency: vector(&frequency)?,
        scale: vector(&scale)?,
        weight: vector(&|c| -scale(c))?,
    })
}

pub(super) fn taps<const N: usize, In: AxisName, Out: AxisName>(
    cx: &mut Context<'_>,
    weight: impl Fn(usize, usize, usize) -> Option<f32>,
    bias: impl Fn(usize) -> Option<f32>,
) -> Result<[Biased<In, Out>; N], LoadError> {
    let mut out = Vec::with_capacity(N);
    for tap in 0..N {
        let coeffs: Vec<bf16> = (0..Out::SIZE * In::SIZE)
            .map(|at| bf16::from_f32(weight(tap, at / In::SIZE, at % In::SIZE).unwrap_or(0.0)))
            .collect();
        let offsets: Vec<f32> = (0..Out::SIZE)
            .map(|o| {
                if tap == 0 {
                    bias(o).unwrap_or(0.0)
                } else {
                    0.0
                }
            })
            .collect();
        out.push(Affine::new(
            HbmTensor::load(cx, HostTensor::<bf16, m![Out, In]>::from_vec(coeffs))?,
            HbmTensor::load(cx, HostTensor::<f32, m![Out]>::from_vec(offsets))?,
        ));
    }
    Ok(out.try_into().unwrap_or_else(|_| unreachable!()))
}
