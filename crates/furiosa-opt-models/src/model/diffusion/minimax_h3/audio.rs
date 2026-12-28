//! Audio decoding on the pipeline's four-chip device.
//!
//! The host adapter packs channel-major latents into time-major rows, launches the complete
//! decoder once and trims waveform padding per channel. Numerical work stays in the Module tree.

use super::flight::{self, Flight};
use crate::Error;
use crate::checkpoint::{borrow, download, overwrite, replace};
use crate::tensor::{Delta, Dtype, Staged, Tensor, alias, host};
use crate::work::block_on;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, embeddings::Chips};
use furiosa_opt_kernels::ops::functional::convolution::frames::{Stereo, Window};
use furiosa_opt_kernels::ops::functional::convolution::input::Latent as Channels;
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_std::prelude::*;

/// Contiguous FP32 architecture latents, before time-major packing and allocation padding.
pub(super) const INPUT_SHAPE: [usize; 3] = [Stereo::SIZE, Channels::SIZE, audio::Latent::SAMPLES];

/// Contiguous FP32 waveform layout returned by `decode`, with allocation padding removed.
pub(super) const OUTPUT_SHAPE: [usize; 3] = [Stereo::SIZE, 1, audio::Samples::SAMPLES];

/// Internal component view; an exposed view additionally retains the complete pipeline owner.
pub(super) struct Decoder {
    model: audio::Decoder<Chips, Hbm>,
}

impl Decoder {
    /// Primes the four-chip audio decoder entry on `device` for already uploaded weights.
    pub(super) fn new(
        model: audio::Decoder<Chips, Hbm>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Loadable::<(&mut Device, &&audio::Decoder<Chips, &Hbm>, &audio::Input)>::load(
            kernel::decode,
            device,
        )
        .map_err(Error::device("audio decoder"))?;
        Ok(Self { model })
    }

    /// Pack and upload checked contiguous FP32 `[2,32,207]` latents without changing values
    /// or folding latent statistics, then decode them into the unpadded waveform.
    pub(super) async fn decode(
        &self,
        device: &mut Device,
        latents: Latents,
    ) -> Result<Vec<f32>, Error> {
        // Complete the replicated upload while its host source is still owned. There is
        // no cancellation point between DMA submission and its completion.
        let input: audio::Input = block_on(latents.pack().to_hbm(&mut device.pdma).into_future())
            .map_err(Error::device("audio decoder"))?;
        input
            .ready()
            .await
            .map_err(Error::device("audio decoder"))?;
        let mut flight = Flight::new(Workspace::allocate(device, input)?, 1);
        let (waveform, accepted) = {
            let model = borrow::<audio::Decoder>(&self.model);
            let work = flight.held_mut();
            let mut waveform: audio::Output = alias(&work.waveform, ..)?;
            let accepted =
                flight::submit_into(device, &model, kernel::decode, &work.input, &mut waveform)?;
            (waveform.into_buffer(), accepted)
        };
        flight.accepted(waveform, accepted);
        let [waveform]: [HbmBuffer; 1] = flight.finish().await?.try_into().map_err(|_| {
            Error::Internal("H3 audio decoder returned an invalid output count".into())
        })?;
        let waveform =
            audio::Output::<Chips>::try_from(waveform).map_err(Error::device("audio decoder"))?;
        // Retain the waveform allocation until the download ends, including errors.
        // Download all four replicas, then consume only the first replica below.
        let samples = block_on(
            waveform
                .to_host::<m![{ Chips }, Stereo, { Symbol<audio::Samples> }]>(&mut device.pdma)
                .into_future(),
        )
        .map(HostTensor::into_vec)
        .map_err(Error::device("audio decoder"))?;
        let mut output = Vec::with_capacity(OUTPUT_SHAPE.into_iter().product());
        for channel in 0..Stereo::SIZE {
            let start = channel * audio::Samples::SIZE;
            output.extend_from_slice(&samples[start..start + audio::Samples::SAMPLES]);
        }
        Ok(output)
    }

    /// Downloads the decoder's weights into host memory.
    pub(super) fn to_host(
        &self,
        device: &mut Device,
    ) -> Result<audio::Decoder<Chips, Staged>, Error> {
        download::<audio::Decoder>(&self.model, device)
    }

    pub(super) fn replace(
        &self,
        delta: &audio::Decoder<Chips, Delta>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Ok(Self {
            model: replace::<audio::Decoder>(&self.model, delta, device)?,
        })
    }

    pub(super) fn overwrite(
        &mut self,
        delta: &audio::Decoder<Chips, Delta>,
        device: &mut Device,
    ) -> Result<(), Error> {
        overwrite::<audio::Decoder>(&mut self.model, delta, device)
    }

    /// The same typed input and output allocations as a call; the entry is already primed.
    pub(super) fn workspace_bytes(&self, device: &mut Device) -> Result<usize, Error> {
        let workspace = super::memory::measure(device, |device| {
            let input =
                audio::Input::<Chips>::alloc(device).map_err(Error::device("audio decoder"))?;
            Workspace::allocate(device, input)
        })?;
        let output = OUTPUT_SHAPE.into_iter().product::<usize>() * size_of::<f32>();
        Ok(workspace.max(output))
    }
}

/// Checked architecture-layout values. Keeping construction separate from packing prevents a
/// correctly sized payload with a different declared layout from reaching the compiled entry.
pub(super) struct Latents {
    values: Vec<f32>,
}

impl Latents {
    pub(super) fn new(latents: &Tensor<host::Dram>) -> Result<Self, Error> {
        if latents.dtype() != Dtype::F32 || latents.shape() != INPUT_SHAPE {
            return Err(Error::InvalidInput(
                "audio decode requires contiguous float32 [2,32,207]".into(),
            ));
        }
        Ok(Self {
            values: bytemuck::pod_collect_to_vec(latents.bytes()?),
        })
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
                .map_err(Error::device("audio decoder"))?
                .into_buffer(),
        })
    }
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
        let latents = |bytes: Vec<u8>, shape: [usize; 3], dtype: Dtype| {
            let latents = Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), dtype)
                .and_then(|latents| latents.to_host())
                .unwrap();
            Latents::new(&latents)
        };
        let rows = latents(f32::to_buf(&values), INPUT_SHAPE, Dtype::F32)
            .unwrap()
            .pack()
            .into_vec();
        assert_eq!(
            [0, 1, 32, 6624, 6656, 6657].map(|index| rows[index]),
            [0., 207., 1., 0., 6624., 6831.]
        );
        for (shape, dtype) in [
            ([2, 32, 208], Dtype::F32),
            ([2, 207, 32], Dtype::F32),
            (INPUT_SHAPE, Dtype::Bf16),
        ] {
            let bytes = vec![0; shape.into_iter().product::<usize>() * dtype.size()];
            assert!(matches!(
                latents(bytes, shape, dtype),
                Err(Error::InvalidInput(_))
            ));
        }
    }
}

/// The shared entry under the audio decoder's stage name.
mod kernel {
    pub(super) use crate::model::forward as decode;
}
