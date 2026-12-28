//! Seven-tap, one-output convolution and a fused waveform clamp.
//!
//! Coefficients and inputs are BF16; products accumulate in FP32 before clipping to `[-1, 1]`.
//! Each stereo channel retains its own contiguous span, including computed rows past the live
//! samples. The caller supplies zeros in the input frame's padding rows.
use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::frames::{self, Blocks, Frames, Groups, LEAD, Row, Stereo, Window};
use crate::Module;
use crate::ops::primitives::Contramap;
use crate::ops::primitives::Ordered;
use crate::ops::primitives::Packets;
use crate::ops::primitives::method::Sub;
use crate::tensor::parallel::Chip;

pub use super::{Band, Lag, Lane, Term};

/// Seven taps into one channel, without bias, followed by a clamp to `[-1, 1]`.
#[derive(DeviceSend)]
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
        // SAFETY: each window's rows are eight-row groups and their offsets within the group.
        let near: Rows<C, S, X> = unsafe {
            frames::FrameAxis::<S>::new()
                .forward(&mut *device, (input, LEAD - 3))
                .reshape()
        };
        let far: Rows<C, S, X> = unsafe {
            frames::FrameAxis::<S>::new()
                .forward(&mut *device, (input, LEAD - 3 + 8))
                .reshape()
        };
        let band: DmTensor<bf16, X, m![Stereo], Blocks<S>, m![Lane, Term, Lag, C]> =
            self.band.borrow().to_dm(&mut device.tdma);
        let register: TrfTensor<bf16, X, m![Stereo], Blocks<S>, m![Lane], m![Term, Lag, C # 16]> =
            Contramap::<
                TrfTensor<_, _, _, _, _, _>,
                Ordered<
                    Packets<
                        m![Lane, Term, Lag],
                        m![C # 16],
                        m![C # 16],
                        m![Lane, Term, Lag],
                        m![C],
                    >,
                    Sub,
                >,
            >::new()
            .forward(device, band.view());
        let samples: DmTensor<f32, X, m![Stereo], Blocks<S>, m![{ Symbol<Groups<S>> }, Lane]> =
            device
                .main
                .begin_interleaved::<Term, _, _, _, _, _>(near.view(), far.view())
                .fetch::<m![{ Symbol<Groups<S>> }, Term, Lag], m![C]>()
                .collect::<m![{ Symbol<Groups<S>> }, Term, Lag], m![C # 16]>()
                .contract_outer::<m![{ Symbol<Groups<S>> }, Term, Lag], m![C # 16], _, _, _>(
                    &register,
                )
                .contract_packet::<m![1]>()
                .contract_time::<m![{ Symbol<Groups<S>> }]>()
                .contract_lane::<m![{ Symbol<Groups<S>> }], m![Lane]>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Max, -1.0f32)
                .vector_clip(ClipBinaryOpF32::Min, 1.0f32)
                .vector_final()
                .commit_trim::<m![Lane]>()
                .commit();
        // SAFETY: each group's eight lanes are its block's rows in order.
        let samples: DmTensor<f32, X, m![Stereo], Blocks<S>, m![{ Row<S> }]> =
            unsafe { samples.reshape() };
        samples.to_hbm(&mut device.tdma)
    }
}
