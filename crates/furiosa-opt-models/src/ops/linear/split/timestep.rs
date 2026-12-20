//! Sinusoidal features for unscaled diffusion timesteps.

use super::{Frequency, Part, Sinusoid};
use crate::Op;
use crate::specialize::SLICES;
use furiosa_opt_std::prelude::*;
use std::io;

/// Cosine followed by sine of each FP32 timestep times its frequencies.
/// The hardware trigonometric instructions require arguments smaller than one turn.
#[derive(DeviceSend)]
pub(crate) struct Timesteps<R: AxisName, C: M> {
    time: HbmTensor<f32, C, m![R, 1 # 8]>,
    frequencies: HbmTensor<f32, C, m![Frequency]>,
}

impl<R: AxisName, C: M + 'static> Timesteps<R, C> {
    /// Upload a nonempty schedule within the model's inclusive timestep range.
    pub(crate) async fn upload(
        device: &mut Device,
        timesteps: &[f32],
        max_timestep: usize,
    ) -> io::Result<Self> {
        if !(1..=R::SIZE).contains(&timesteps.len())
            || !timesteps
                .iter()
                .all(|t| (0.0..=max_timestep as f32).contains(t))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid diffusion timesteps",
            ));
        }
        let mut values = vec![0.0; R::SIZE * 8];
        for (row, time) in values.chunks_exact_mut(8).zip(timesteps) {
            row[0] = *time;
        }
        let frequencies = (0..Frequency::SIZE)
            .map(|j| (-10000f32.ln() * j as f32 / Frequency::SIZE as f32).exp());
        Ok(Self {
            time: HostTensor::<f32, m![R, 1 # 8]>::from_vec(values)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?,
            frequencies: HostTensor::<f32, m![Frequency]>::from_vec(frequencies)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?,
        })
    }
}

// Each cluster takes half the schedule, one timestep per slice.
type Clusters<R> = m![R / (R / 2)];
type Slices<R> = m![R % (R / 2) # { SLICES }];
type Tile<D, C, R, E = m![Frequency]> = DmTensor<D, C, Clusters<R>, Slices<R>, E>;
type Waves = m![Part, Frequency];
type Pack = m![Frequency % 8];
type Time = m![Frequency / 8];
type Narrow = m![Frequency / 8, Frequency % 8 / 4];
type Lanes = m![Frequency % 4];

impl<R: AxisName, C: M> Op<()> for Timesteps<R, C> {
    type Output = HbmTensor<f32, C, m![R, Sinusoid]>;

    fn forward(&self, device: &mut Device, (): ()) -> Self::Output {
        const {
            // TDMA must split the padded row axis evenly across the two clusters' slices.
            assert!(R::SIZE >= 2 && (2 * SLICES).is_multiple_of(R::SIZE));
        }
        let time: Tile<f32, C, R, m![1 # 8]> = self.time.view().to_dm(&mut device.tdma);
        let time = device
            .sub
            .begin(time.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf::<m![1 # 8]>();
        let frequency: Tile<f32, C, R> = self.frequencies.view().to_dm(&mut device.tdma);
        let angle: Tile<f32, C, R> = device
            .main
            .begin(frequency.view())
            .fetch::<Time, Pack>()
            .collect::<Time, Pack>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Narrow, Lanes>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &time)
            .vector_widen_concat::<Time, Pack>()
            .vector_final()
            .commit_trim::<Pack>()
            .commit();
        let turns: Tile<i32, C, R> = device
            .main
            .begin(angle.view())
            .fetch::<Time, Pack>()
            .collect::<Time, Pack>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Narrow, Lanes>()
            .vector_fp_div(core::f32::consts::TAU)
            .vector_widen_concat::<Time, Pack>()
            .vector_fp_to_fxp(31)
            .vector_final()
            .commit_trim::<Pack>()
            .commit();

        // Use an exactly representable high part of tau. Subtract its small
        // residual separately to preserve low bits on the largest angles.
        const HIGH: f32 = 6.28125;
        const LOW: f32 = (core::f64::consts::TAU - HIGH as f64) as f32;
        let reduce =
            |device: &mut Device, angle: &Tile<f32, C, R>, factor: f32| -> Tile<f32, C, R> {
                let multiple = device
                    .sub
                    .begin(turns.view())
                    .fetch::<Time, Pack>()
                    .collect::<Time, Pack>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp_to_fp(31)
                    .vector_narrow_split::<Narrow, Lanes>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), factor)
                    .vector_widen_concat::<Time, Pack>()
                    .vector_final()
                    .to_vrf::<m![Frequency]>();
                device
                    .main
                    .begin(angle.view())
                    .fetch::<Time, Pack>()
                    .collect::<Time, Pack>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<Narrow, Lanes>()
                    .vector_fp_binary(FpBinaryOp::SubF, &multiple)
                    .vector_widen_concat::<Time, Pack>()
                    .vector_final()
                    .commit_trim::<Pack>()
                    .commit()
            };
        let reduced = reduce(device, &angle, HIGH);
        let reduced = reduce(device, &reduced, LOW);
        let mut both = Tile::<f32, C, R, Waves>::new();
        let mut wave = |device: &mut Device, op, at| {
            device
                .main
                .begin(reduced.view())
                .fetch::<Time, Pack>()
                .collect::<Time, Pack>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<Narrow, Lanes>()
                .vector_fp_unary(op)
                .vector_widen_concat::<Time, Pack>()
                .vector_final()
                .commit_trim::<Pack>()
                .commit_view(
                    both.view_mut()
                        .tile::<m![Part], 1, m![Part = 1 #{!} 2,Frequency]>(at),
                );
        };
        wave(device, FpUnaryOp::Cos, 0);
        wave(device, FpUnaryOp::Sin, 1);
        let output: HbmTensor<f32, C, m![R, { Waves }]> = both.to_hbm(&mut device.tdma);
        // SAFETY: each sinusoid concatenates all cosines, then all sines.
        unsafe { output.reshape() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{axis::Rows, parallel::Chip};
    use crate::tests::{DEVICE, forward};
    use furiosa_opt_std::runtime::launch;

    #[tokio::test(flavor = "current_thread")]
    async fn embeds_raw_timesteps_and_zero_pads_the_schedule() {
        type Steps = Rows<128>;
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(forward.topology());
        let times: Vec<_> = (0..=999).rev().step_by(8).map(|t| t as f32).collect();
        let input = Timesteps::<Steps, Chip>::upload(&mut device, &times, 1000)
            .await
            .unwrap();
        let output = launch(forward, (&mut device, &input, (), &mut (), ()))
            .await
            .unwrap()
            .to_host::<m![Steps, Sinusoid]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (row, features) in output.chunks_exact(Sinusoid::SIZE).enumerate() {
            let time = f64::from(times.get(row).copied().unwrap_or_default());
            for (lane, &value) in features.iter().enumerate() {
                let j = lane % Frequency::SIZE;
                let angle = time / 10_000f64.powf(j as f64 / Frequency::SIZE as f64);
                let expected = if lane < Frequency::SIZE {
                    angle.cos()
                } else {
                    angle.sin()
                };
                // Allow trig approximation and FP32 frequency error growing with the angle.
                assert!(
                    (f64::from(value) - expected).abs() <= 2f64.powi(-12) + angle * 4e-7,
                    "time {time}, lane {lane}: {value} vs {expected}"
                );
            }
        }
    }
}
