//! Seven-tap, one-output convolution and a fused waveform clamp.
//!
//! Coefficients and inputs are BF16; products accumulate in FP32 before clipping to `[-1, 1]`.
//! Each stereo channel retains its own contiguous span, including computed rows past the live
//! samples. The caller supplies zeros in the input frame's padding rows.
use crate::Module;
use crate::functional::convolution::frames;
use crate::functional::convolution::frames::{Blocks, Frames, Groups, LEAD, Row, Stereo, Window};
pub use crate::functional::convolution::{Band, Lag, Lane, Term};
use crate::primitives::contract::Nest;
use crate::primitives::hardware::ve::{Interleaved, Packets};
use crate::primitives::{Contract, Transport, contract, contramap};
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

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
            band: band.into_tensor(),
            shape: PhantomData,
        }
    }
}

/// `clamp(sum_k sum_c w[k, c] x[t + k - 3, c], -1, 1)` for seven taps.
impl<'x, C: AxisName, S: Window, X: M, T> Module<&'x Frames<bf16, C, S, X>> for Waveform<C, X, T>
where
    T: Borrow<HbmTensor<bf16, X, m![Lane, Term, Lag, C]>>,
{
    type Output = HbmTensor<f32, X, m![Stereo, { Symbol<S> }]>;

    fn forward(&self, device: &mut Device, input: &'x Frames<bf16, C, S, X>) -> Self::Output {
        const { assert!(C::SIZE > 0 && C::SIZE <= 16) };
        type Rows<C, S, X> =
            DmTensor<bf16, X, m![Stereo], Blocks<S>, m![{ Symbol<Groups<S>> }, Lag, C]>;
        // SAFETY: a group's eight lags are the block's consecutive rows; only the axes are renamed.
        let near: Rows<C, S, X> =
            unsafe { frames::rows::<_, _, S, _>(&mut *device, input, LEAD - 3).reshape() };
        let far: Rows<C, S, X> =
            unsafe { frames::rows::<_, _, S, _>(&mut *device, input, LEAD - 3 + 8).reshape() };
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
