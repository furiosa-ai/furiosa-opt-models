//! A latent's rows lifted for the convolution that folds the input projection into its own taps.
//!
//! - The input projection is linear and the convolution after it zero-pads its input, so the two
//!   fold into one convolution over the latent channels and a channel of ones that is zero on the
//!   padding rows, which carries the projection's bias exactly at the edges too.
//! - Parameter loading decides whether an input normalization is folded into the coefficients;
//!   this operation only prepares the lifted rows.
use crate::primitives::hardware::layout::Hbm;
use crate::primitives::{Transport, contramap};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

use super::frames::{self, Frames, Pads, Stereo, Window};
use crate::Module;
use crate::tensor::Chip;

axes![Latent = 32, Halves = 2];

/// A latent's channels, a ones channel, then channels the folded coefficients weigh by zero.
#[derive(Clone, Debug)]
pub struct Lifted;

impl AxisName for Lifted {
    const NAME: Ident = Ident::new("Lifted");
    const SIZE: usize = 2 * Latent::SIZE;
}

/// The latent's rows, the span's rows after the live samples ignored.
pub type Rows<S, X = Chip> = HbmTensor<f32, X, m![Stereo, { Symbol<S> }, Latent]>;

/// `[z, 1, 1, 0, ...]` on every live row, zero on the padding rows.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Lift;

impl<'x, S: Window, X: M> Module<&'x Rows<S, X>> for Lift {
    type Output = Frames<f32, Lifted, S, X>;

    // The rows' chip mapping decides how many chips a decoder that starts here runs on.
    const TOPOLOGY: Topology = Topology {
        chips: X::SIZE as u8,
        pes: 8,
    };

    fn forward(&self, device: &mut Device, latent: &'x Rows<S, X>) -> Self::Output {
        let mut lifted = Frames::<f32, Lifted, S, X>::new();
        let mut ones: DmTensor<f32, X, m![1 # 2], m![1 # 256], m![Stereo, Latent]> =
            DmTensor::new();
        ones.view_mut().memset(0.0, &mut device.sub);
        // Device memsets cover whole eight bytes; the second one is written on a zero coefficient.
        ones.view_mut()
            .tile::<m![Latent], 2, m![Stereo, Latent = 2 #{!} Latent]>(0)
            .memset(1.0, &mut device.sub);
        {
            let interior: HbmTensorViewMut<
                '_,
                f32,
                X,
                m![Stereo, { Symbol<S> } #{!} ({ frames::FrameRows<S> }), Halves, Latent],
            > = Hbm::<_, _>::regroup_view_mut(S::interior(&mut lifted));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    latent.view(),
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
            let interior: HbmTensorViewMut<
                '_,
                f32,
                X,
                m![Stereo, { Symbol<S> } #{!} ({ frames::FrameRows<S> }), Halves, Latent],
            > = Hbm::<_, _>::regroup_view_mut(S::interior(&mut lifted));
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
