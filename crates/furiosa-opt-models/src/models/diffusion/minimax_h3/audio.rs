//! Audio decoding on the pipeline's four-chip device.
//!
//! The host adapter packs channel-major latents into time-major rows, launches the complete
//! decoder once and trims waveform padding per channel. Numerical work stays in the Module tree.

use super::occupied;
use crate::Error;
use crate::checkpoint::transfer::{borrow, download, overwrite, replace};
use crate::checkpoint::{Delta, Host};
use crate::models::forward;
use crate::tensor::{Dtype, Tensor, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{audio, embeddings::Chips};
use furiosa_opt_kernels::ops::convolution::{
    frames::{Stereo, Window},
    input::Latent as Channels,
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;

/// Contiguous FP32 architecture latents, before time-major packing and allocation padding.
const INPUT_SHAPE: [usize; 3] = [Stereo::SIZE, Channels::SIZE, audio::Latent::SAMPLES];

/// Contiguous FP32 waveform layout returned by `decode`, with allocation padding removed.
pub(super) const OUTPUT_SHAPE: [usize; 3] = [Stereo::SIZE, 1, audio::Samples::SAMPLES];

/// Internal component view; an exposed view additionally retains the complete pipeline owner.
pub(super) struct Decoder {
    model: audio::Decoder<Chips, Dram>,
}

impl Decoder {
    /// Primes the four-chip audio decoder entry on `device` for already uploaded weights.
    pub(super) fn new(
        model: audio::Decoder<Chips, Dram>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Loadable::<(&mut Device, &&audio::Decoder<Chips, &Dram>, &audio::Input)>::load(
            forward, device,
        )?;
        Ok(Self { model })
    }

    /// Pack and upload checked contiguous FP32 `[2,32,207]` latents without changing values
    /// or folding latent statistics, then decode them into the unpadded waveform.
    pub(super) async fn decode(
        &self,
        device: &mut Device,
        latents: Latents,
    ) -> Result<Vec<f32>, Error> {
        let latents = latents.pack();
        let input: audio::Input = latents.to_hbm(&mut device.pdma).await?;
        let mut waveform = audio::Output::<Chips>::alloc(device)?;
        let model = borrow::<audio::Decoder>(&self.model);
        launch(forward, (&mut *device, &&model, &input))
            .output(&mut waveform)
            .await?;
        // Every chip decodes the same waveform, so the first replica is the whole result.
        let waveform = waveform.into_buffer();
        let host = waveform
            .slice(0usize, ..)?
            .to_host(&mut device.pdma)
            .await?;
        let samples =
            HostTensor::<f32, m![Stereo, { Symbol<audio::Samples> }]>::try_from(host)?.into_vec();
        let channels = samples.chunks_exact(audio::Samples::SIZE);
        Ok(channels
            .flat_map(|channel| &channel[..audio::Samples::SAMPLES])
            .copied()
            .collect())
    }

    /// Downloads the decoder's weights into host memory.
    pub(super) fn to_host(
        &self,
        device: &mut Device,
    ) -> Result<audio::Decoder<Chips, Host>, Error> {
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

    /// Bytes a chip gives up for one call, or for the waveform it returns if that takes more.
    pub(super) fn workspace_bytes(device: &Device) -> usize {
        let workspace = [
            audio::Input::<Chips>::size(),
            audio::Output::<Chips>::size(),
        ];
        let output = Chips::SIZE * OUTPUT_SHAPE.into_iter().product::<usize>() * size_of::<f32>();
        occupied(device, workspace).max(occupied(device, [output]))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Channel-major latents pack time-major with a zeroed last row; other layouts are refused.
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
        let mut expected = Vec::with_capacity(rows.len());
        for batch in 0..Stereo::SIZE {
            for time in 0..audio::Latent::SAMPLES {
                for channel in 0..Channels::SIZE {
                    expected.push(
                        values[(batch * Channels::SIZE + channel) * audio::Latent::SAMPLES + time],
                    );
                }
            }
            expected.extend([0.0; Channels::SIZE]);
        }
        assert_eq!(rows, expected);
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
