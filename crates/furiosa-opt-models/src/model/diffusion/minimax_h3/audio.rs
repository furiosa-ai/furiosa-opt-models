//! Audio decoding on the pipeline's shared four-chip device context.
//!
//! The host adapter packs channel-major latents into time-major rows, launches the complete
//! decoder once and trims waveform padding per channel. Numerical work stays in the Module tree.

use super::flight::{self, Flight};
use crate::checkpoint::borrow;
use crate::model::diffusion::{SharedDevice, block_on};
use crate::tensor::alias;
use crate::{Error, Hbm};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, embeddings::Chips};
use furiosa_opt_kernels::ops::convolution::{
    frames::{Stereo, Window},
    input::Latent as Channels,
};
use furiosa_opt_std::prelude::*;
use std::{io, sync::Arc};

/// Contiguous FP32 architecture latents, before time-major packing and allocation padding.
pub(super) const INPUT_SHAPE: [usize; 3] = [Stereo::SIZE, Channels::SIZE, audio::Latent::SAMPLES];

/// Contiguous FP32 waveform layout returned by `decode`, with allocation padding removed.
pub(super) const OUTPUT_SHAPE: [usize; 3] = [Stereo::SIZE, 1, audio::Samples::SAMPLES];

/// Internal component view; an exposed view additionally retains the complete pipeline owner.
pub(super) struct Decoder {
    model: Arc<audio::Decoder<Chips, Hbm>>,
    device: SharedDevice,
}

impl Decoder {
    /// Primes the four-chip audio decoder entry on `device` for already uploaded weights.
    pub(super) fn new(
        model: Arc<audio::Decoder<Chips, Hbm>>,
        device: SharedDevice,
    ) -> Result<Self, Error> {
        device.with_device(|device| {
            Loadable::<(&mut Device, &&audio::Decoder<Chips, &Hbm>, &audio::Input)>::load(
                kernel::decode,
                device,
            )
            .map_err(io::Error::other)?;
            Ok(())
        })?;
        Ok(Self { model, device })
    }

    /// Pack and upload checked contiguous FP32 `[2,32,207]` latents without changing values
    /// or folding latent statistics. Allocate the same waveform workspace before admission.
    pub(super) async fn prepare(&self, input: Latents<'_>) -> Result<Prepared, Error> {
        let packed = input.pack();
        let input: audio::Input =
            self.device.with_device(|device| {
                // Complete the replicated upload while its host source is still owned. There is
                // no cancellation point between DMA submission and its completion.
                Ok(block_on(packed.to_hbm(&mut device.pdma).into_future())
                    .map_err(io::Error::other)?)
            })?;
        input.ready().await.map_err(io::Error::other)?;
        let workspace = self
            .device
            .with_device(|device| Workspace::allocate(device, input))?;
        Ok(Prepared(workspace))
    }

    /// Consume uploaded device operands and return as soon as the decoder launch is accepted.
    pub(super) async fn decode(&self, input: Prepared) -> Result<Output, Error> {
        let mut flight = Flight::new(input.0, 1);
        self.device.with_device(|device| {
            let model = borrow::<audio::Decoder>(&self.model);
            let (waveform, accepted) = {
                let work = flight.held_mut();
                let mut waveform: audio::Output = alias(&work.waveform, ..)?;
                let accepted = flight::submit_into(
                    device,
                    &model,
                    kernel::decode,
                    &work.input,
                    &mut waveform,
                )?;
                (waveform.into_buffer(), accepted)
            };
            flight.accepted(waveform, accepted);
            Ok(())
        })?;
        Ok(Output(flight))
    }

    /// The same typed input and output allocations as a call; the entry is already primed.
    pub(super) fn workspace_bytes(&self) -> Result<usize, Error> {
        self.device.with_device(|device| {
            super::memory::measure(device, |device| {
                let input = audio::Input::<Chips>::alloc(device).map_err(io::Error::other)?;
                Workspace::allocate(device, input)
            })
        })
    }
}

/// Uploaded, checked decoder operands; no latent upload occurs in `decode`.
pub(super) struct Prepared(Workspace);

/// Accepted decoder work retaining its device operands until conversion or cancellation.
pub(super) struct Output(Flight<Workspace>);

impl Output {
    pub(super) async fn wait(&self) -> Result<(), Error> {
        self.0.wait().await
    }

    pub(super) async fn to_host(self, device: &SharedDevice) -> Result<Vec<f32>, Error> {
        let [waveform]: [HbmBuffer; 1] =
            self.0.finish().await?.try_into().map_err(|_| {
                io::Error::other("H3 audio decoder returned an invalid output count")
            })?;
        let waveform = audio::Output::<Chips>::try_from(waveform).map_err(io::Error::other)?;
        let samples = device.with_device(|device| {
            // Retain the waveform allocation until the download ends, including errors.
            // Download all four replicas, then consume only the first replica below.
            Ok(block_on(
                waveform
                    .to_host::<m![{ Chips }, Stereo, { Symbol<audio::Samples> }]>(&mut device.pdma)
                    .into_future(),
            )
            .map(HostTensor::into_vec)
            .map_err(io::Error::other)?)
        })?;
        let mut output = Vec::with_capacity(OUTPUT_SHAPE.into_iter().product());
        for channel in 0..Stereo::SIZE {
            let start = channel * audio::Samples::SIZE;
            output.extend_from_slice(&samples[start..start + audio::Samples::SAMPLES]);
        }
        Ok(output)
    }
}

/// A checked architecture-layout view. Keeping construction separate from packing prevents a
/// correctly sized payload with a different declared layout from reaching the compiled entry.
pub(super) struct Latents<'a> {
    values: &'a [f32],
}

impl<'a> Latents<'a> {
    pub(super) fn new(shape: &[usize], values: &'a [f32]) -> io::Result<Self> {
        if shape != INPUT_SHAPE || values.len() != INPUT_SHAPE.into_iter().product::<usize>() {
            return Err(invalid(
                "audio decode requires contiguous float32 [2,32,207]",
            ));
        }
        Ok(Self { values })
    }

    fn pack(self) -> HostTensor<f32, m![Stereo, { Symbol<audio::Latent> }, Channels]> {
        let mut rows = vec![0.0_f32; Stereo::SIZE * audio::Latent::SIZE * Channels::SIZE];
        for batch in 0..Stereo::SIZE {
            for time in 0..audio::Latent::SAMPLES {
                for channel in 0..Channels::SIZE {
                    let source = (batch * Channels::SIZE + channel) * audio::Latent::SAMPLES + time;
                    let destination =
                        (batch * audio::Latent::SIZE + time) * Channels::SIZE + channel;
                    rows[destination] = self.values[source];
                }
            }
        }
        HostTensor::from_vec(rows)
    }
}

struct Workspace {
    input: audio::Input,
    waveform: HbmBuffer,
}

impl Workspace {
    fn allocate(device: &mut Device, input: audio::Input) -> Result<Self, Error> {
        Ok(Self {
            input,
            waveform: audio::Output::<Chips>::alloc(device)
                .map_err(io::Error::other)?
                .into_buffer(),
        })
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check channel-major to time-major packing and the zero-padded final time row.
    #[test]
    fn preserves_audio_latents() {
        let values: Vec<f32> = (0..INPUT_SHAPE.into_iter().product::<usize>())
            .map(|index| index as f32)
            .collect();
        let rows = Latents::new(&INPUT_SHAPE, &values)
            .unwrap()
            .pack()
            .into_vec();
        assert_eq!(
            [0, 1, 32, 6624, 6656, 6657].map(|index| rows[index]),
            [0., 207., 1., 0., 6624., 6831.]
        );
        for shape in [[2, 32, 208], [2, 207, 32]] {
            assert_eq!(
                Latents::new(&shape, &values).err().unwrap().kind(),
                io::ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            Latents::new(&INPUT_SHAPE, &values[..values.len() - 1])
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
}

/// The shared entry under the audio decoder's stage name.
mod kernel {
    pub(super) use crate::model::forward as decode;
}
