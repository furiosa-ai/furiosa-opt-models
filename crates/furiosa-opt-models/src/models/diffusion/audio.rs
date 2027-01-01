//! Audio decoding on the pipeline's four-chip device.
//!
//! The host pads each latent channel to its allocation, launches the complete decoder once and
//! trims the waveform's padding per channel. Numerical work stays in the Module tree.

use super::occupied;
use crate::Error;
use crate::checkpoint::transfer::borrow;
use crate::models::forward;
use crate::tensor::{Dtype, Tensor, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio_vae::Latent as Channels;
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio_vae::{self, Stereo};
use furiosa_opt_kernels::models::diffusion::minimax_h3::transformer::Chips;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;

/// Decodes FP32 `[2, 32, 207]` latents, without folding latent statistics, into the unpadded
/// waveform; refuses another shape.
pub(super) async fn decode(
    parameters: &audio_vae::Decoder<Chips, Dram>,
    device: &mut Device,
    latents: &Tensor<host::Dram>,
) -> Result<Vec<f32>, Error> {
    let input: audio_vae::Input = pack(latents)?.to_hbm(&mut device.pdma).await?;
    let mut waveform = audio_vae::Output::<Chips>::alloc(device)?;
    let model = borrow::<audio_vae::Decoder>(parameters);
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
        HostTensor::<f32, m![Stereo, { Symbol<audio_vae::Samples> }]>::try_from(host)?.into_vec();
    let channels = samples.chunks_exact(audio_vae::Samples::SIZE);
    Ok(channels
        .flat_map(|channel| &channel[..audio_vae::Samples::SAMPLES])
        .copied()
        .collect())
}

/// Primes the decoder's entry on `device`.
pub(super) fn prime(device: &Device) -> Result<(), Error> {
    Loadable::<(
        &mut Device,
        &&audio_vae::Decoder<Chips, &Dram>,
        &audio_vae::Input,
    )>::load(forward, device)?;
    Ok(())
}

/// Bytes a chip gives up for one call, or for the waveform it returns if that takes more.
pub(super) fn workspace_bytes(device: &Device) -> usize {
    let workspace = [
        audio_vae::Input::<Chips>::size(),
        audio_vae::Output::<Chips>::size(),
    ];
    let output = Chips::SIZE * OUTPUT_SHAPE.into_iter().product::<usize>() * size_of::<f32>();
    occupied(device, workspace).max(occupied(device, [output]))
}

/// Each channel's samples, then one zero; refuses `latents` of another shape.
fn pack(
    latents: &Tensor<host::Dram>,
) -> Result<HostTensor<f32, m![Stereo, Channels, { Symbol<audio_vae::LatentFrames> }]>, Error> {
    if latents.dtype() != Dtype::F32 || latents.shape() != INPUT_SHAPE {
        return Err(Error::InvalidInput(
            "audio decode requires contiguous float32 [2,32,207]".into(),
        ));
    }
    let values: Vec<f32> = bytemuck::pod_collect_to_vec(latents.bytes()?);
    let channels = values.chunks_exact(audio_vae::LatentFrames::SAMPLES);
    let padding = [0.0; audio_vae::LatentFrames::SIZE - audio_vae::LatentFrames::SAMPLES];
    Ok(HostTensor::from_vec(channels.flat_map(|channel| {
        channel.iter().copied().chain(padding)
    })))
}

/// Contiguous FP32 architecture latents, before allocation padding.
const INPUT_SHAPE: [usize; 3] = [
    Stereo::SIZE,
    Channels::SIZE,
    audio_vae::LatentFrames::SAMPLES,
];

/// Contiguous FP32 waveform layout returned by `decode`, with allocation padding removed.
pub(super) const OUTPUT_SHAPE: [usize; 3] = [Stereo::SIZE, 1, audio_vae::Samples::SAMPLES];

#[cfg(test)]
mod tests {
    use super::*;

    /// Each channel keeps its samples and gains a zero; other layouts are refused.
    #[test]
    fn preserves_audio_latents() {
        let values: Vec<f32> = (0..INPUT_SHAPE.into_iter().product::<usize>())
            .map(|index| index as f32)
            .collect();
        let latents = |bytes: Vec<u8>, shape: [usize; 3], dtype: Dtype| {
            let latents = Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), dtype)
                .and_then(|latents| latents.to_host())
                .unwrap();
            pack(&latents)
        };
        let rows = latents(f32::to_buf(&values), INPUT_SHAPE, Dtype::F32)
            .unwrap()
            .into_vec();
        assert_eq!(
            [0, 206, 207, 208, 6656, 13311].map(|index| rows[index]),
            [0., 206., 0., 207., 6624., 0.]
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
