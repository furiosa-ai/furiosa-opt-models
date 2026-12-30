//! [`Load`] of the last convolution, a band over the channels of each sample.

use crate::Error;
use crate::checkpoint::load::{RawReader, Target};
use crate::checkpoint::{Load, Loader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::waveform::{
    Band, Lag, Lane, Term, Waveform,
};
use furiosa_opt_kernels::modules::convolution::Convolution;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

fn band_values<C: AxisName, Chips: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<bf16>, Error> {
    const TAPS: usize = 7;
    let channels = C::SIZE;
    let normed = loader.normed(&[1, channels, TAPS])?;
    Ok(normed.map(move |normed| {
        let band: Vec<bf16> = (0..Lane::SIZE)
            .flat_map(|lane| {
                let normed = &normed;
                (0..Term::SIZE * Lag::SIZE).flat_map(move |row| {
                    (0..channels).map(move |channel| {
                        let value = match row.checked_sub(lane).filter(|&tap| tap < TAPS) {
                            Some(tap) => normed[channel * TAPS + tap] as f32,
                            None => 0.0,
                        };
                        bf16::from_f32(value)
                    })
                })
            })
            .collect();
        band.repeat(Chips::SIZE)
    }))
}

impl<C: AxisName, Chips: M + 'static, T: Target<RawReader<bf16>>> Load
    for Convolution<Band<C, Chips, T>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", "", |l| l.leaf(band_values::<C, Chips>))?;
            Ok(Self {
                weight,
                bias: (),
                pads: PhantomData,
            })
        })
    }
}

impl<C: AxisName, Chips: M + 'static, T: Target<RawReader<bf16>>> Load for Waveform<C, Chips, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let band = l.field("band", "", |l| l.leaf(band_values::<C, Chips>))?;
            Ok(Self {
                band,
                shape: PhantomData,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{Storage, Transfer, View, load_at, transfer};
    use crate::models::forward;
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_kernels::kernels::convolution::frames::{
        FrameRows, Frames, LEAD, Span, Stereo,
    };
    use furiosa_opt_kernels::tensor::Chip;
    use std::collections::BTreeMap;

    axes![Channels = 8];
    type Signal = Span<32, 8, 29>;

    const TAPS: usize = 7;

    /// The stored coefficients as the checkpoint defines them, `[channel][tap]`: the direction
    /// over its norm, times the magnitude, in BF16.
    fn coefficients(magnitude: f32, direction: &[f32]) -> Vec<f64> {
        let norm = (direction.iter())
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        (direction.iter())
            .map(|&v| {
                let normalized = f64::from(magnitude) * f64::from(v) / norm;
                f64::from(bf16::from_f32(normalized as f32).to_f32())
            })
            .collect()
    }

    /// The waveform head as a load leaves it in HBM, from stored `weight_g` and `weight_v`.
    fn loaded(magnitude: f32, direction: &[f32], device: &mut Device) -> Waveform<Channels> {
        let stored = |values: &[f32], shape: [usize; 3]| {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), Dtype::F32).unwrap()
        };
        let tensors = BTreeMap::from([
            (
                "conv_post.weight_g".to_owned(),
                stored(&[magnitude], [1, 1, 1]),
            ),
            (
                "conv_post.weight_v".to_owned(),
                stored(direction, [1, Channels::SIZE, TAPS]),
            ),
        ]);
        let source = load_at::<<Waveform<Channels> as Transfer>::In<Storage>>(
            View::from_tensors(&tensors),
            "conv_post",
        );
        transfer::load::<Waveform<Channels>>(&source.unwrap(), device).unwrap()
    }

    /// Every tap in isolation checks orientation, stereo order, slice seams, and both padded
    /// edges. A signed multichannel case then checks accumulation and both clamp boundaries.
    #[tokio::test]
    async fn waveform_matches_independent_convolution_and_clamp() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let samples = Signal::SAMPLES;
        let signal = |stereo: usize, row: usize, channel: usize| {
            ((row * 17 + channel * 11 + stereo * 7) % 61) as f32 / 8.0 - 3.75
        };
        let frame = <FrameRows<Signal>>::SIZE;
        let mut rows = vec![bf16::from_f32(0.0); Stereo::SIZE * frame * Channels::SIZE];
        for (at, value) in rows.iter_mut().enumerate() {
            let (row, channel) = (at / Channels::SIZE, at % Channels::SIZE);
            if let Some(live) = (row % frame).checked_sub(LEAD).filter(|&row| row < samples) {
                *value = bf16::from_f32(signal(row / frame, live, channel));
            }
        }
        let input: Frames<bf16, Channels, Signal> =
            HostTensor::<bf16, m![Stereo, { FrameRows<Signal> }, Channels]>::from_vec(rows)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        for case in 0..=TAPS {
            let impulse = case < TAPS;
            let (magnitude, direction): (f32, Vec<f32>) = if impulse {
                let mut direction = vec![0.0; Channels::SIZE * TAPS];
                direction[case * TAPS + case] = 1.0;
                (1.0, direction)
            } else {
                let ramp = (0..Channels::SIZE * TAPS).map(|i| (i as f32 - 23.0) / 32.0);
                (1.75, ramp.collect())
            };
            let layer = loaded(magnitude, &direction, &mut device);
            let output: HbmTensor<f32, Chip, m![Stereo, { Symbol<Signal> }]> =
                launch(forward, (&mut device, &layer, &input))
                    .await
                    .unwrap();
            let actual = output
                .to_host::<m![Stereo, { Symbol<Signal> }]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let weights = coefficients(magnitude, &direction);
            let mut clamped = [false; 2];
            for (at, &got) in actual.iter().enumerate() {
                let (stereo, row) = (at / Signal::SIZE, at % Signal::SIZE);
                let (mut sum, mut absolute) = (0.0f64, 0.0f64);
                for tap in 0..TAPS {
                    let Some(source) = (row + tap).checked_sub(3).filter(|&row| row < samples)
                    else {
                        continue;
                    };
                    for channel in 0..Channels::SIZE {
                        let product = weights[channel * TAPS + tap]
                            * f64::from(signal(stereo, source, channel));
                        sum += product;
                        absolute += product.abs();
                    }
                }
                clamped[0] |= sum < -1.0;
                clamped[1] |= sum > 1.0;
                let (got, want) = (f64::from(got), sum.clamp(-1.0, 1.0));
                // BF16 products are exact in FP32, so this bounds a sum of the 56 terms in any
                // order, and clamping cannot amplify its error.
                let bound = 56.0 * f64::from(f32::EPSILON) * absolute + 1e-7;
                assert!(
                    (got - want).abs() <= bound,
                    "case {case}, stereo {stereo}, row {row}: {got} vs {want}"
                );
                assert!((-1.0..=1.0).contains(&got));
            }
            if impulse {
                assert_eq!(clamped, [true, true], "impulse case {case}");
            }
        }
    }
}
