//! Transposed convolution, torch's `conv_transpose1d`: one leaf, [`ConvolutionTranspose`], dense
//! over phases or depthwise as a band.
//!
//! - Dense: `y[s m + p]` for each phase `p` reads `x[m - 1 ..= m + 1]` only, so one three-tap
//!   convolution with `s` times the output channels computes every phase of a row, and the phases
//!   of a row are its consecutive samples.
//! - Depthwise by two: an output block of four input rows times two phases takes eight lanes, and a
//!   window pair of sixteen input rows covers its reach (`x[t + 2 ..= t + 8]`). Its output is the
//!   signal's fixed-point copy, which SnakeBeta reads.
use super::frames::{Blocks, Frames, Groups, LEAD, Pads, Phase, Stereo, Window};
use super::tiling::{Narrow, Strategy};
use super::{Chunks, Flit, Lag, Packet, Split, Term, frames};
use crate::Module;
use crate::primitives::contract::Nest;
use crate::primitives::hardware::layout::Dm;
use crate::primitives::hardware::ve::{Interleaved, Packets, ReadAs};
use crate::primitives::{Contract, Transport, contract, contramap};
use crate::tensor::memory::Transfer;
use crate::tensor::{Chip, Parameter};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

axes![Three = 3, Quad = 4, Half = 2];

type Group<S> = Symbol<Groups<S>>;

/// Every phase of every output channel, phase outermost.
#[derive(Debug)]
pub struct Phased<Out, const STRIDE: usize>(PhantomData<Out>);

impl<Out, const STRIDE: usize> Clone for Phased<Out, STRIDE> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Out, const STRIDE: usize> Copy for Phased<Out, STRIDE> {}

impl<Out: AxisName, const STRIDE: usize> AxisName for Phased<Out, STRIDE> {
    const NAME: Ident = Ident::new("Phased");
    const SIZE: usize = STRIDE * Out::SIZE;
}

/// Dense coefficients `[phase * out, tap, in]`: phase `p`, tap `k` holds the transposed kernel's
/// coefficient `s (1 - k) + p + padding`, zero outside it; held as `T`, owned or borrowed.
pub type Coefficients<
    In,
    Out,
    const STRIDE: usize,
    X = Chip,
    T = HbmTensor<bf16, X, m![{ Symbol<Phased<Out, STRIDE>> }, Three, In]>,
> = Parameter<m![{ Symbol<Phased<Out, STRIDE>> }, Three, In], X, T>;

/// An FP32 bias per output channel of dense coefficients, repeated for every phase.
pub type Bias<Out, const STRIDE: usize, X = Chip> =
    HbmTensor<f32, X, m![{ Symbol<Phased<Out, STRIDE>> }]>;

/// A frame's rows counted in up-sampled rows.
#[derive(Clone, Debug)]
pub struct ScaledAxis<S, const STRIDE: usize>(PhantomData<S>);

impl<S: AxisName, const STRIDE: usize> AxisName for ScaledAxis<S, STRIDE> {
    const NAME: Ident = Ident::new("Scaled");
    const SIZE: usize = STRIDE * (LEAD + S::SIZE + LEAD);
}

type Scaled<S, const STRIDE: usize> = Symbol<ScaledAxis<S, STRIDE>>;

/// A span whose `STRIDE`-fold up-sampling a model computes, and the span the model names to hold
/// it.
pub(crate) trait Upsampled<const STRIDE: usize>: Window {
    type Output: Window;
}

/// torch's transposed convolution `y[o, t] = b[o] + sum_c sum_k w[c, o, k] x[c, (t + pad - k) /
/// STRIDE]` over `STRIDE`-divisible `t + pad - k`; padding rows hold what `P` reads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ConvolutionTranspose<W, B, const STRIDE: usize, P = ()> {
    pub weight: W,
    pub bias: B,
    pub pads: PhantomData<P>,
}

/// The phased coefficients and the bias of every phase on every chip of `X`.
/// Three taps into every phase of every output channel in FP32, the phases then unfolded into
/// consecutive rows.
impl<'x, In, Out, const STRIDE: usize, S, U, P, X, T, B> Module<&'x Frames<f32, In, S, X>>
    for ConvolutionTranspose<Coefficients<In, Out, STRIDE, X, T>, B, STRIDE, P>
where
    In: AxisName,
    Out: AxisName,
    S: Upsampled<STRIDE, Output = U>,
    U: Window,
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
        let phased = super::Dense {
            weight: self.weight.tensor(),
            bias: self.bias.borrow(),
        }
        .forward(&mut *device, (input, 1));
        let mut output = Frames::<f32, Out, U, X>::new();
        unfold(device, &phased, &mut output);
        P::fill(device, &mut output, S::SAMPLES);
        output
    }
}

/// Integer bits of the fixed-point copy of the up-sampled signal: `|u| < 2^9`.
pub(crate) const INTEGER: u32 = 10;

/// Depthwise coefficients by two: lane `(row % 4, phase)` and group `row / 4 % 2` weigh the 16
/// window-pair rows from 5 before the block's first input, a BF16 sum of two (`Split`).
pub type UpBand<X = Chip> = HbmTensor<bf16, X, m![Quad, Phase, Half, Split, Term, Lag]>;

/// `u[c, 2t + p] = sum_m w_p[m] x[c, clamp(t + m - 5)]`, then its Q10.21 fixed-point copy, for
/// every row of each block; `input` repeats its edge samples over its padding rows.
impl<'x, D: MaterializableScalar + FetchCast<bf16>, C: AxisName, S: Window, X: M, U>
    Module<&'x Frames<D, C, S, X>> for ConvolutionTranspose<U, (), 2>
where
    U: Borrow<UpBand<X>>,
{
    type Output = frames::Upsampled<i32, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<D, C, S, X>) -> Self::Output {
        const {
            assert!(matches!(
                Strategy::of(C::SIZE, C::SIZE, Strategy::reach(2), 2),
                Strategy::Depthwise
            ))
        };
        let band: &UpBand<X> = self.weight.borrow();
        type Rows<D, C, S, X> = DmTensor<D, X, m![Stereo], Blocks<S>, m![{ Group<S> }, Lag, C]>;
        let near: Rows<D, C, S, X> =
            Dm::<_, _, _, _>::regroup(frames::rows::<_, _, S, _>(&mut *device, input, LEAD - 5));
        let far: Rows<D, C, S, X> = Dm::<_, _, _, _>::regroup(frames::rows::<_, _, S, _>(
            &mut *device,
            input,
            LEAD - 5 + 8,
        ));
        let band = contramap::<
            DmTensor<bf16, X, m![Stereo], Blocks<S>, m![Quad, Phase, Half, Split, Term, Lag]>,
            { Transport::Tdma },
            (),
            _,
        >(device, band);
        let register: TrfTensor<
            bf16,
            X,
            m![Stereo],
            Blocks<S>,
            m![Quad, Phase],
            m![Half, Split, Term, Lag],
        > = contramap::<
            TrfTensor<_, _, _, _, _, _>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![Quad, Phase, Half, Split], m![Term, Lag]>,
            _,
        >(device, band.view());
        // Every window row streams once for each of the coefficients' two BF16 parts.
        type Time<C, S> = m![{ Group<S> }, { Chunks<C> }, Half, Split, Term, Lag];
        type Summed<C, S> = m![
            { Group<S> },
            { Chunks<C> },
            Half,
            Quad,
            Phase,
            C % ({ Symbol<Narrow<C>> }) / 8
        ];
        let fixed: DmTensor<i32, X, m![Stereo], Blocks<S>, m![{ Group<S> }, Half, Quad, Phase, C]> =
            contract(
                device,
                Contract::<
                    DmTensor<i32, _, _, _, _>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Interleaved<
                            Term,
                            ReadAs<
                                bf16,
                                Packets<Time<C, S>, Flit<C>, Flit<C>, Time<C, S>, Packet<C>>,
                            >,
                        >,
                        Packets<Time<C, S>, Flit<C>>,
                        Packets<m![{ Group<S> }, { Chunks<C> }, Half], Packet<C>>,
                        Packets<Summed<C, S>, m![C % 8]>,
                    >,
                >::then(LaneMode::Sequential, |x| x.plain().to_fixed(INTEGER)),
                ((near.view(), far.view()), &register, ()),
            );
        Dm::<_, _, _, _>::regroup(fixed)
    }
}

/// Writes each phase of a row as the row's consecutive samples.
fn unfold<Out: AxisName, const STRIDE: usize, S: Window, U: Window, X: M>(
    device: &mut Device,
    phased: &Frames<f32, Phased<Out, STRIDE>, S, X>,
    output: &mut Frames<f32, Out, U, X>,
) {
    // SAFETY: the phased rows are consecutive output samples; only the row axis is renamed.
    let rows: HbmTensorView<'_, f32, X, m![Stereo, { Symbol<U> } # ({ Scaled<S, STRIDE> }), Out]> =
        unsafe { S::window(phased, LEAD).reshape() };
    contramap::<_, { Transport::Tdma }, (), _>(device, (rows, U::interior(output)));
}

#[cfg(test)]
mod tests {
    use super::super::frames::{FrameRows, Frames, LEAD, Span, Stereo, Window};
    use super::Phased;
    use crate::tensor::Chip;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::*;
    use furiosa_opt_std::runtime::launch;

    struct Fixture;

    axes![Wide = 512, Narrow = 8];

    impl Fixture {
        fn unfold<Out: AxisName, const STRIDE: usize, S: Window, U: Window>(
            device: &mut Device,
            phased: &Frames<f32, Phased<Out, STRIDE>, S>,
        ) -> Frames<f32, Out, U> {
            let mut output = Frames::<f32, Out, U>::new();
            super::unfold(device, phased, &mut output);
            output
        }

        /// Each phase of a row is written as the row's consecutive samples, for a stride of two and
        /// five.
        async fn unfolds<Out: AxisName, const STRIDE: usize, S: Window, U: Window>(
            run: impl AsyncFnOnce(
                &mut Device,
                &Frames<f32, Phased<Out, STRIDE>, S>,
            ) -> Frames<f32, Out, U>,
            device: &mut Device,
        ) {
            let (channels, rows) = (Out::SIZE, LEAD + S::SIZE + LEAD);
            let values: Vec<f32> = (0..2 * rows * STRIDE * channels)
                .map(|i| i as f32)
                .collect();
            let phased = HostTensor::<
                f32,
                m![Stereo, { FrameRows<S> }, { Symbol<Phased<Out, STRIDE>> }],
            >::from_vec(values.clone())
            .to_hbm::<Chip, m![Stereo, { FrameRows<S> }, { Symbol<Phased<Out, STRIDE>> }]>(
                &mut device.pdma,
            )
            .await
            .unwrap();
            let output = run(device, &phased).await;
            let actual = output
                .to_host::<m![Stereo, { FrameRows<U> }, Out]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let out_rows = LEAD + U::SIZE + LEAD;
            let mut bad = 0;
            for b in 0..2 {
                for s in 0..S::SIZE {
                    for p in 0..STRIDE {
                        for c in 0..channels {
                            let want = values[((b * rows + LEAD + s) * STRIDE + p) * channels + c];
                            let got = actual[(b * out_rows + LEAD + s * STRIDE + p) * channels + c];
                            if got != want {
                                bad += 1;
                            }
                        }
                    }
                }
            }
            assert_eq!(bad, 0, "{bad} misplaced samples for stride {STRIDE}");
        }
    }

    #[device(chip = 1)]
    fn wide(
        device: &mut Device,
        phased: &Frames<f32, Phased<Wide, 5>, Span<208, 8, 207>>,
    ) -> Frames<f32, Wide, Span<1040, 8, 1035>> {
        Fixture::unfold::<Wide, 5, Span<208, 8, 207>, Span<1040, 8, 1035>>(device, phased)
    }
    #[device(chip = 1)]
    fn narrow(
        device: &mut Device,
        phased: &Frames<f32, Phased<Narrow, 2>, Span<208, 8, 207>>,
    ) -> Frames<f32, Narrow, Span<416, 8, 414>> {
        Fixture::unfold::<Narrow, 2, Span<208, 8, 207>, Span<416, 8, 414>>(device, phased)
    }
    #[tokio::test(flavor = "current_thread")]
    async fn unfold_places_phases() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(wide.topology());
        Fixture::unfolds::<Narrow, 2, Span<208, 8, 207>, Span<416, 8, 414>>(
            async |device, phased| launch(narrow, (device, phased)).await.unwrap(),
            &mut device,
        )
        .await;
        Fixture::unfolds::<Wide, 5, Span<208, 8, 207>, Span<1040, 8, 1035>>(
            async |device, phased| launch(wide, (device, phased)).await.unwrap(),
            &mut device,
        )
        .await;
    }
}
