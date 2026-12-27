//! Waveform decoder weights (`Waveform`, `WaveformPe4`, `Block`, `Unit`) and checkpoint loaders.

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::tensor::axis;

pub use launch::*;

use super::base::{BlockBase, WaveformBase};
use super::upsample::Upsample;
use super::*;

pub mod launch;

/// 4-PE residual unit weights.
#[derive(DeviceSend)]
pub struct Unit<C: Twin, W = CausalConv7<C, <C as Twin>::Out>> {
    pub act1: Snake<C>,
    pub conv1: W,
    pub act2: Snake<C>,
    pub conv2: CausalConv<C, C::Out, Tap1>,
}

/// 4-PE decoder block weights.
#[derive(DeviceSend)]
pub struct Block<T, C: Twin, In: AxisName = First, W = CausalConv7<C, <C as Twin>::Out>> {
    pub snake: Snake<In>,
    pub transpose: T,
    pub units: [Unit<C, W>; 3],
}

/// 4-PE fast waveform weights.
#[derive(DeviceSend)]
pub struct WaveformPe4 {
    pub conv: CausalConv<Latent, First, Tap7>,
    pub block1_snake: Snake<First>,
    pub block1_transpose: [CausalConv<First, FirstOut, Tap2>; 4],
    pub block1_units: [Unit<Second, CausalConv7Full<Second, SecondOut>>; 3],
    pub block2:
        Block<CausalConv<Second, Phased2, Tap2>, Third, Second, CausalConv7<Third, ThirdOut>>,
    pub block3:
        Block<CausalConv<Third, Phased3, Tap2>, Fourth, Third, CausalConv7<Fourth, FourthOut>>,
    pub block4:
        Block<CausalConv2Full<Fourth, Phased4>, Fifth, Fourth, CausalConv7Full<Fifth, FifthOut>>,
    pub snake: Snake<Fifth>,
    pub output_head: OutputConv7<Fifth>,
    pub conv0: HbmBuffer,
}

/// Topology-dispatched waveform weights.
pub enum WaveformBackend {
    Base(Box<WaveformBase>),
    Pe4(Box<WaveformPe4>),
}

/// Shared framed upsample buffers exposed for `tests/qwen3_tts.rs`.
#[derive(DeviceSend)]
pub struct Framed {
    pub twice: HbmBuffer,
    pub latents: HbmBuffer,
}

/// The decoder past its transformer.
pub struct Waveform {
    pub upsample: [Upsample; 2],
    pub framed: Framed,
    pub backend: WaveformBackend,
}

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

// ---------------------------------------------------------------------------

impl Waveform {
    pub(super) fn read(cx: &mut Context<'_>, from: &Checkpoint) -> Result<Self, LoadError> {
        let latent = Latent::SIZE;
        let upsample = [
            Upsample::read(cx, from, "0")?,
            Upsample::read(cx, from, "1")?,
        ];
        let (conv_w, conv_b) = (
            floats(
                cx,
                from,
                "decoder.0.conv.weight",
                &[STORED[0], latent, TAPS],
            )?,
            floats(cx, from, "decoder.0.conv.bias", &[STORED[0]])?,
        );
        let framed = Framed {
            twice: zeros::<axis::Rows<{ LEAD + 256 }>, Latent>(cx)?,
            latents: zeros::<axis::Rows<{ LEAD + 512 }>, Latent>(cx)?,
        };

        let backend = if cx.is_pe4() {
            let conv = CausalConv::<Latent, First, Tap7>::pack(
                cx,
                |out, tap, inp| conv_w[(out * latent + inp) * TAPS + tap],
                |out| conv_b[out],
            )?;
            let (block1_snake, block1_transpose, block1_units) = read_block1_pe4(cx, from)?;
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
            let (ow, ob) = (
                floats(cx, from, "decoder.6.conv.weight", &[1, stored, TAPS])?,
                floats(cx, from, "decoder.6.conv.bias", &[1])?,
            );
            let output_head = OutputConv7::<Fifth>::pack(cx, |tap, c| ow[c * TAPS + tap], ob[0])?;
            let conv0 = zeros::<axis::Rows<{ LEAD + 512 }>, Latent>(cx)?;
            WaveformBackend::Pe4(Box::new(WaveformPe4 {
                conv,
                block1_snake,
                block1_transpose,
                block1_units,
                block2,
                block3,
                block4,
                snake,
                output_head,
                conv0,
            }))
        } else {
            let conv = taps::<TAPS, Latent, First>(
                cx,
                |tap, out, inp| Some(conv_w[(out * latent + inp) * TAPS + tap]),
                |out| Some(conv_b[out]),
            )?;
            let block1 = BlockBase::read(cx, from, 1)?;
            let block2 = BlockBase::read(cx, from, 2)?;
            let block3 = BlockBase::read(cx, from, 3)?;
            let block4 = BlockBase::read(cx, from, 4)?;
            let snake = snake::<Fifth16>(cx, from, "decoder.5", STORED[4], FifthBase::SIZE)?;
            let stored = STORED[4];
            let (ow, ob) = (
                floats(cx, from, "decoder.6.conv.weight", &[1, stored, TAPS])?,
                floats(cx, from, "decoder.6.conv.bias", &[1])?,
            );
            let coeff = |tap: Option<usize>, inp: usize| {
                let channel = inp % FifthBase::SIZE;
                tap.filter(|&t| t < TAPS && channel < stored)
                    .map(|t| ow[channel * TAPS + t])
            };
            let [block] = taps::<1, WindowBase, Samples>(
                cx,
                |_, out, inp| coeff((inp / FifthBase::SIZE + 6).checked_sub(out), inp),
                |_| Some(ob[0]),
            )?;
            let [before] = taps::<1, WindowBase, Samples>(
                cx,
                |_, out, inp| coeff((inp / FifthBase::SIZE).checked_sub(BLOCK - 6 + out), inp),
                |_| None,
            )?;
            WaveformBackend::Base(Box::new(WaveformBase {
                conv,
                block1,
                block2,
                block3,
                block4,
                snake,
                output: [block, before],
                first: zeros::<axis::Rows<{ BASE_LEAD + 512 }>, First>(cx)?,
                second: zeros::<axis::Rows<{ BASE_LEADS[0] + 4096 }>, Second>(cx)?,
                third: zeros::<axis::Rows<{ BASE_LEADS[1] + 20480 }>, Third>(cx)?,
                fourth: zeros::<axis::Rows<{ BASE_LEADS[2] + 81920 }>, FourthBase>(cx)?,
                fifth: zeros::<axis::Rows<{ BASE_LEADS[3] + 245760 }>, FifthBase>(cx)?,
                output_buf: zeros::<axis::Rows<{ BLOCK + 2048 * BLOCK }>, FifthBase>(cx)?,
            }))
        };
        Ok(Self {
            upsample,
            framed,
            backend,
        })
    }
}

macro_rules! impl_block_read {
    ($fn_name:ident, $tr:ident < $($ta:ty),* >, $uconv:ident, $uread:ident) => {
        impl<In: AxisName, P: AxisName, C: Twin> Block<$tr<$($ta),*>, C, In, $uconv<C, C::Out>> {
            fn $fn_name(cx: &mut Context<'_>, from: &Checkpoint, at: usize) -> Result<Self, LoadError> {
                let (inputs, outputs, rate) = (STORED[at - 1], STORED[at], RATES[at - 1]);
                assert_eq!((In::SIZE, C::SIZE, P::SIZE), (inputs, outputs, rate * outputs));
                let prefix = format!("decoder.{at}.block");
                let snake = snake::<In>(cx, from, &format!("{prefix}.0"), inputs, inputs)?;
                let width = 2 * rate;
                let weight = floats(cx, from, &format!("{prefix}.1.conv.weight"), &[inputs, outputs, width])?;
                let bias = floats(cx, from, &format!("{prefix}.1.conv.bias"), &[outputs])?;
                let transpose = $tr::<$($ta),*>::pack(
                    cx,
                    |out, tap_idx, c| weight[(c * outputs + out % outputs) * width + (1 - tap_idx) * rate + out / outputs],
                    |out| bias[out % outputs],
                )?;
                let units = [
                    Unit::<C, $uconv<C, C::Out>>::$uread(cx, from, &format!("{prefix}.2"))?,
                    Unit::<C, $uconv<C, C::Out>>::$uread(cx, from, &format!("{prefix}.3"))?,
                    Unit::<C, $uconv<C, C::Out>>::$uread(cx, from, &format!("{prefix}.4"))?,
                ];
                Ok(Self { snake, transpose, units })
            }
        }
    };
}

impl_block_read!(read_causal, CausalConv<In, P, Tap2>, CausalConv7, read);
impl_block_read!(read_causal_full, CausalConv2Full<In, P>, CausalConv7Full, read_full);

macro_rules! impl_unit_read {
    ($conv_ty:ident, $fn_name:ident) => {
        impl<C: Twin> Unit<C, $conv_ty<C, C::Out>> {
            fn $fn_name(
                cx: &mut Context<'_>,
                from: &Checkpoint,
                at: &str,
            ) -> Result<Self, LoadError> {
                let channels = C::SIZE;
                let act1 = snake::<C>(cx, from, &format!("{at}.act1"), channels, channels)?;
                let w1 = floats(
                    cx,
                    from,
                    &format!("{at}.conv1.conv.weight"),
                    &[channels, channels, TAPS],
                )?;
                let b1 = floats(cx, from, &format!("{at}.conv1.conv.bias"), &[channels])?;
                let conv1 = $conv_ty::<C, C::Out>::pack(
                    cx,
                    |o, k, c| w1[(o * channels + c) * TAPS + k],
                    |o| b1[o],
                )?;
                let act2 = snake::<C>(cx, from, &format!("{at}.act2"), channels, channels)?;
                let w2 = floats(
                    cx,
                    from,
                    &format!("{at}.conv2.conv.weight"),
                    &[channels, channels, 1],
                )?;
                let b2 = floats(cx, from, &format!("{at}.conv2.conv.bias"), &[channels])?;
                let conv2 = CausalConv::<C, C::Out, Tap1>::pack(
                    cx,
                    |o, _, c| w2[o * channels + c],
                    |o| b2[o],
                )?;
                Ok(Self {
                    act1,
                    conv1,
                    act2,
                    conv2,
                })
            }
        }
    };
}

impl_unit_read!(CausalConv7, read);
impl_unit_read!(CausalConv7Full, read_full);

fn read_block1_pe4(
    cx: &mut Context<'_>,
    from: &Checkpoint,
) -> Result<
    (
        Snake<First>,
        [CausalConv<First, FirstOut, Tap2>; 4],
        [Unit<Second, CausalConv7Full<Second, SecondOut>>; 3],
    ),
    LoadError,
> {
    let (inputs, outputs, rate) = (STORED[0], STORED[1], RATES[0]);
    let prefix = "decoder.1.block";
    let snake = snake::<First>(cx, from, &format!("{prefix}.0"), inputs, inputs)?;
    let width = 2 * rate;
    let weight = floats(
        cx,
        from,
        &format!("{prefix}.1.conv.weight"),
        &[inputs, outputs, width],
    )?;
    let bias = floats(cx, from, &format!("{prefix}.1.conv.bias"), &[outputs])?;
    let mut qs = Vec::with_capacity(4);
    for q in 0..4 {
        let q_base = q * FirstOut::SIZE;
        qs.push(CausalConv::<First, FirstOut, Tap2>::pack(
            cx,
            |out, tap_idx, c| {
                let global_out = q_base + out;
                let (phase, o) = (global_out / outputs, global_out % outputs);
                weight[(c * outputs + o) * width + (1 - tap_idx) * rate + phase]
            },
            |out| bias[(q_base + out) % outputs],
        )?);
    }
    let units = [
        Unit::<Second, CausalConv7Full<Second, SecondOut>>::read_full(
            cx,
            from,
            &format!("{prefix}.2"),
        )?,
        Unit::<Second, CausalConv7Full<Second, SecondOut>>::read_full(
            cx,
            from,
            &format!("{prefix}.3"),
        )?,
        Unit::<Second, CausalConv7Full<Second, SecondOut>>::read_full(
            cx,
            from,
            &format!("{prefix}.4"),
        )?,
    ];
    Ok((
        snake,
        qs.try_into().unwrap_or_else(|_| unreachable!()),
        units,
    ))
}
