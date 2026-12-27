//! PR #99 8-PE baseline speech-decoder ops and weight trees (`Convolution`, `SnakeBeta`,
//! `OutputHead`, `UpsampleBase`, `BlockBase`, `WaveformBase`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::load::{Checkpoint, Context, LoadError};
use crate::ops::normalization::LayerNorm;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::clamp::Clamp;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;
use crate::{Module, Op};

use super::*;

// ---------------------------------------------------------------------------

/// `N` tap projections summed in one launch.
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
        let mut sum = Op::forward(&self.0[0], &mut *device, &windows[0]);
        for tap in 1..N {
            let term = Op::forward(&self.0[tap], &mut *device, &windows[tap]);
            sum = Op::forward(&Add, &mut *device, (&sum, &term));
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
        let term = Op::forward(self.0, &mut *device, x);
        Op::forward(&Add, &mut *device, (x, &term))
    }
}

/// Fused final 2-window output head + `clamp(-1, 1)` for PR #99 baseline.
#[derive(DeviceSend)]
pub struct OutputHead<'a>(pub &'a [Biased<WindowBase, Samples>; 2]);

impl<X> !Op<X> for OutputHead<'_> {}

impl<'x, B: AxisName, E> Module<&'x [HbmTensor<bf16, Chip, m![B, WindowBase]>; 2], E, &mut ()>
    for OutputHead<'_>
{
    type Output = HbmTensor<bf16, Chip, m![B, Samples]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        windows: &'x [HbmTensor<bf16, Chip, m![B, WindowBase]>; 2],
    ) -> Self::Output {
        type Unit1 =
            Clamp<F32<{ (-1.0_f32).to_bits() as usize }>, F32<{ 1.0_f32.to_bits() as usize }>>;
        let wave = Convolution(self.0).forward(&mut *device, (), &mut (), windows);
        Op::forward(&Unit1::default(), &mut *device, &wave)
    }
}

pub(super) const CONVNEXT_LN_EPS: f32 = 1e-6;
pub(super) const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// `nn.LayerNorm` for PR #99 baseline ConvNeXt blocks.
pub type BaseNorm =
    LayerNorm<HbmTensor<bf16, Chip, m![Latent]>, HbmTensor<f32, Chip, m![1]>, { EPSILON }>;

/// PR #99 baseline ConvNeXt block.
#[derive(DeviceSend)]
pub struct ConvNeXtBase {
    pub dwconv: Taps<Latent, LatentOut>,
    pub norm: BaseNorm,
    pub pwconv1: Biased<Latent, Expanded>,
    pub pwconv2: Biased<Expanded, Latent>,
}

/// PR #99 baseline upsampler.
#[derive(DeviceSend)]
pub struct UpsampleBase {
    pub transpose: Biased<Latent, Phases>,
    pub block: ConvNeXtBase,
}

/// PR #99 baseline residual unit.
#[derive(DeviceSend)]
pub struct UnitBase<C: Phased, const N: usize> {
    pub act1: Snake<C>,
    pub conv1: [Biased<C, C::Out>; N],
    pub act2: Snake<C>,
    pub conv2: Biased<C, C::Out>,
}

/// PR #99 baseline decoder block.
#[derive(DeviceSend)]
pub struct BlockBase<
    In: AxisName,
    Out: AxisName,
    P: AxisName,
    W: Phased,
    const A: usize,
    const B: usize,
    const C: usize,
> {
    pub snake: Snake<In>,
    pub transpose: [Biased<In, P>; 2],
    pub units: (UnitBase<W, A>, UnitBase<W, B>, UnitBase<W, C>),
    pub channels: PhantomData<Out>,
}

/// PR #99 baseline 8-PE waveform weights.
#[derive(DeviceSend)]
pub struct WaveformBase {
    pub conv: Taps<Latent, First>,
    pub block1: BlockBase<First, Second, Phased1, Second, 7, 7, 7>,
    pub block2: BlockBase<Second, Third, Phased2, Wide2, 3, 5, 12>,
    pub block3: BlockBase<Third2, FourthBase, Wide3, Wide3, 2, 4, 8>,
    pub block4: BlockBase<Fourth4, FifthBase, Wide4, Wide4, 2, 3, 6>,
    pub snake: Snake<Fifth16>,
    pub output: [Biased<WindowBase, Samples>; 2],
    pub first: HbmBuffer,
    pub second: HbmBuffer,
    pub third: HbmBuffer,
    pub fourth: HbmBuffer,
    pub fifth: HbmBuffer,
    pub output_buf: HbmBuffer,
}

// ---------------------------------------------------------------------------
// 4-PE fast waveform weights & single-launch kernels

impl<
    In: AxisName,
    Out: AxisName,
    P: AxisName,
    W: Phased,
    const A: usize,
    const B: usize,
    const C: usize,
> BlockBase<In, Out, P, W, A, B, C>
{
    pub(super) fn read(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        at: usize,
    ) -> Result<Self, LoadError> {
        let (inputs, outputs, rate) = (STORED[at - 1], STORED[at], RATES[at - 1]);
        const { assert!(P::SIZE.is_multiple_of(Out::SIZE) && W::SIZE == W::PHASES * Out::SIZE) };
        let samples = P::SIZE / (rate * Out::SIZE);
        let channels = In::SIZE / samples;
        assert_eq!(
            (P::SIZE, In::SIZE),
            (samples * rate * Out::SIZE, samples * channels)
        );
        let prefix = format!("decoder.{at}.block");
        let snake = snake(cx, from, &format!("{prefix}.0"), inputs, channels)?;
        let width = 2 * rate;
        let weight = floats(
            cx,
            from,
            &format!("{prefix}.1.conv.weight"),
            &[inputs, outputs, width],
        )?;
        let bias = floats(cx, from, &format!("{prefix}.1.conv.bias"), &[outputs])?;
        let tap = |inp: usize, out: usize, half: usize, phase: usize| {
            weight[(inp * outputs + out) * width + half * rate + phase]
        };
        let split = |out: usize, inp: usize| {
            let (sample, o) = (out / Out::SIZE, out % Out::SIZE);
            let (i, c) = (inp / channels, inp % channels);
            (c < inputs && o < outputs).then_some((sample / rate, sample % rate, o, i, c))
        };
        let [own] = taps::<1, In, P>(
            cx,
            |_, out, inp| {
                let (s, phase, o, i, c) = split(out, inp)?;
                match s.checked_sub(i)? {
                    0 => Some(tap(c, o, 0, phase)),
                    1 => Some(tap(c, o, 1, phase)),
                    _ => None,
                }
            },
            |out| (out % Out::SIZE < outputs).then(|| bias[out % Out::SIZE]),
        )?;
        let [before] = taps::<1, In, P>(
            cx,
            |_, out, inp| {
                let (s, phase, o, i, c) = split(out, inp)?;
                (s == 0 && i + 1 == samples).then(|| tap(c, o, 1, phase))
            },
            |_| None,
        )?;
        let units = (
            UnitBase::<W, A>::read(
                cx,
                from,
                &format!("{prefix}.2"),
                (outputs, Out::SIZE),
                DILATIONS[0],
            )?,
            UnitBase::<W, B>::read(
                cx,
                from,
                &format!("{prefix}.3"),
                (outputs, Out::SIZE),
                DILATIONS[1],
            )?,
            UnitBase::<W, C>::read(
                cx,
                from,
                &format!("{prefix}.4"),
                (outputs, Out::SIZE),
                DILATIONS[2],
            )?,
        );
        Ok(Self {
            snake,
            transpose: [own, before],
            units,
            channels: PhantomData,
        })
    }
}

impl<W: Phased, const N: usize> UnitBase<W, N> {
    fn read(
        cx: &mut Context<'_>,
        from: &Checkpoint,
        at: &str,
        (stored, channels): (usize, usize),
        dilation: usize,
    ) -> Result<Self, LoadError> {
        let phases = W::PHASES;
        assert_eq!(N, row_taps(phases, dilation));
        let apart = row_dilation(phases, dilation);
        let act1 = snake(cx, from, &format!("{at}.act1"), stored, channels)?;
        let w1 = floats(
            cx,
            from,
            &format!("{at}.conv1.conv.weight"),
            &[stored, stored, TAPS],
        )?;
        let b1 = floats(cx, from, &format!("{at}.conv1.conv.bias"), &[stored])?;
        let conv1 = taps::<N, W, W::Out>(
            cx,
            |tap, out, inp| {
                let (j, o, i, c) = (
                    out / channels,
                    out % channels,
                    inp / channels,
                    inp % channels,
                );
                let lag = (j + phases * (N - 1 - tap) * apart).checked_sub(i)?;
                let k = (lag.is_multiple_of(dilation) && o < stored && c < stored)
                    .then(|| (TAPS - 1).checked_sub(lag / dilation))
                    .flatten()?;
                Some(w1[(o * stored + c) * TAPS + k])
            },
            |out| (out % channels < stored).then(|| b1[out % channels]),
        )?;
        let act2 = snake(cx, from, &format!("{at}.act2"), stored, channels)?;
        let w2 = floats(
            cx,
            from,
            &format!("{at}.conv2.conv.weight"),
            &[stored, stored, 1],
        )?;
        let b2 = floats(cx, from, &format!("{at}.conv2.conv.bias"), &[stored])?;
        let [conv2] = taps::<1, W, W::Out>(
            cx,
            |_, out, inp| {
                let (j, o, i, c) = (
                    out / channels,
                    out % channels,
                    inp / channels,
                    inp % channels,
                );
                (j == i && o < stored && c < stored).then(|| w2[o * stored + c])
            },
            |out| (out % channels < stored).then(|| b2[out % channels]),
        )?;
        Ok(Self {
            act1,
            conv1,
            act2,
            conv2,
        })
    }
}
