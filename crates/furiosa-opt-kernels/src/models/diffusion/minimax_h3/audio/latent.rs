//! A latent's rows lifted for the convolution that folds the input projection into its own taps.
//!
//! - The input projection is linear and the convolution after it zero-pads its input, so the two
//!   fold into one convolution over the latent channels and a channel of ones that is zero on the
//!   padding rows, which carries the projection's bias exactly at the edges too.
//! - Parameter loading decides whether an input normalization is folded into the coefficients;
//!   this operation only prepares the lifted rows.
use crate::Module;
use crate::functional::convolution::frames;
use crate::functional::convolution::frames::{Frames, Pads, Stereo, Window};
use crate::primitives::contramap::{Columns, Fill};
use crate::primitives::{Transport, contramap};
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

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

impl<'x, S: Window, X: M> Module<&'x Channels<S, X>> for Lift {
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
        let mut rows = Block::<S, X, m![{ frames::Row<S> }, Latent]>::new();
        contramap::<
            Block<S, X, m![{ frames::Row<S> }, Latent]>,
            { Transport::Te(Tu::Main) },
            Columns<f32, m![1], frames::Row<S>, m![Latent]>,
            _,
        >(&mut *device, (channels.view(), rows.view_mut()));
        let mut lifted = Frames::<f32, Lifted, S, X>::new();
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
