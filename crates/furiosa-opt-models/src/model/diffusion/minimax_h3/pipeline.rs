//! The placed components of one pipeline; each request's state is owned by its caller.

use super::{
    audio, condition, condition::Conditioner, denoiser, memory, request, text, video, weights,
};
use crate::Error;
use crate::checkpoint::config::kinds::minimax_h3::Inputs;
use crate::checkpoint::upload;
use crate::model::diffusion::block_on;
use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::{Chips, Condition, Width};
use furiosa_opt_kernels::models::diffusion::minimax_h3::packing::{Capacity, PARTS, Plan};
use furiosa_opt_kernels::models::diffusion::minimax_h3::request::Envelope;
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    audio as model_audio, denoiser as model_denoiser, video as model_video,
};
use furiosa_opt_std::prelude::*;
use std::sync::Arc;

/// HBM denoiser and decoder weights beside the partly streamed encoder.
pub(super) struct Pipeline<const N: usize, R, K, T: AxisName, A, V> {
    inputs: Inputs,
    envelope: Envelope<R, K>,
    encoder: text::Encoder,
    conditioner: Conditioner<N, T>,
    denoiser: denoiser::Denoiser<R, K, T, A, V>,
    video: video::Decoder,
    audio: audio::Decoder,
}

impl<
    const N: usize,
    R: AxisName + Send + Sync,
    K: AxisName + Send + Sync,
    T: AxisName + Send + Sync,
    A: AxisName + Send + Sync,
    V: AxisName + Send + Sync,
> Pipeline<N, R, K, T, A, V>
{
    /// Uploads prepared weights to `device`, primes entries, measures call workspaces, and sizes
    /// the text encoder prefix.
    pub(super) fn from_prepared(
        prepared: weights::Prepared,
        device: &mut Device,
        limits: text::Limits,
    ) -> Result<Self, Error> {
        if prepared.text.capacity() != N {
            return Err(Error::InvalidInput(
                "prepared encoder capacity differs from the compiled pipeline".into(),
            ));
        }
        let capacity = Capacity::new(N)?;
        let envelope = Envelope::<R, K>::new(capacity)?;
        let maximum = envelope.check_maximum::<T, A, V>()?;
        let weights::Prepared {
            inputs,
            denoiser: host_denoiser,
            video: host_video,
            audio: host_audio,
            text,
        } = prepared;
        let denoiser_weights =
            Arc::new(upload::<model_denoiser::Denoiser>(&host_denoiser, device)?);
        drop(host_denoiser);
        let video_weights = Arc::new(upload::<model_video::Decoder>(&host_video, device)?);
        drop(host_video);
        let audio_weights = Arc::new(upload::<model_audio::Decoder>(&host_audio, device)?);
        drop(host_audio);
        let conditioner = Conditioner::new(Arc::clone(&denoiser_weights), device)?;
        let denoiser = denoiser::Denoiser::new(denoiser_weights, device)?;
        let video = video::Decoder::new(video_weights, device)?;
        let audio = audio::Decoder::new(audio_weights, device)?;
        let reserved = {
            let prepared = request::Prepared::<R, K, T, A, V>::new(
                &envelope,
                maximum,
                &vec![[0.0; 3]; maximum.key_count()],
                inputs.transformer().rope_theta(),
            )?;
            let request = block_on(request::Request::upload(prepared, device))?;
            let rows = block_on(
                HostTensor::<bf16, m![{ Chips }, T, Width]>::zero()
                    .to_hbm(&mut device.pdma)
                    .into_future(),
            )
            .map_err(Error::device("pipeline"))?;
            Arc::new(denoiser::State::new(
                request,
                condition::Text {
                    plan: maximum,
                    rows,
                },
            )?)
        };
        let memory = memory::Budget {
            condition: conditioner.workspace_bytes(device)?,
            denoising: denoiser
                .workspace_bytes(device, &reserved)?
                .max(denoiser.workspace_bytes_cached(device, &reserved)?),
            video: video.workspace_bytes(device)?,
            audio: audio.workspace_bytes(device)?,
        };
        let limits = text::Limits {
            beside: limits.beside.max(memory.call()),
            ..limits
        };
        let encoder = text::Encoder::from_prepared(text, device, limits)?;
        drop(reserved);
        Ok(Self {
            inputs,
            envelope,
            encoder,
            conditioner,
            denoiser,
            video,
            audio,
        })
    }

    pub(super) fn denoiser(&self) -> &denoiser::Denoiser<R, K, T, A, V> {
        &self.denoiser
    }

    pub(super) fn video(&self) -> &video::Decoder {
        &self.video
    }

    pub(super) fn audio(&self) -> &audio::Decoder {
        &self.audio
    }

    /// Encodes formatted prompt tokens into contiguous rows of `Condition::SIZE` values each.
    pub(super) async fn encode(
        &self,
        device: &mut Device,
        tokens: &[i32],
    ) -> Result<Vec<bf16>, Error> {
        let rows = self.encoder.encode(device, tokens).await?;
        let bytes_per_row = Condition::SIZE * std::mem::size_of::<bf16>();
        let mut bytes = vec![0_u8; rows.len() * bytes_per_row];
        // Every chip holds the same rows, so one batched download reads the first replica.
        let sources = rows
            .iter()
            .map(|row| row.slice(0..1, ..).map_err(Error::device("pipeline")))
            .collect::<Result<Vec<_>, Error>>()?;
        let copies = sources
            .into_iter()
            .zip(bytes.chunks_exact_mut(bytes_per_row));
        block_on(device.pdma.to_host(copies).into_future()).map_err(Error::device("pipeline"))?;
        Ok(bytes
            .chunks_exact(2)
            .map(|word| bf16::from_bits(u16::from_le_bytes([word[0], word[1]])))
            .collect())
    }

    /// Conditions one checked plan on the framework's contiguous BF16 prompt rows, without
    /// running the encoder again. The result serves every denoising step of that prompt.
    pub(super) async fn prepare(
        &self,
        device: &mut Device,
        plan: Plan,
        positions: &[[f64; 3]],
        encoded: &[bf16],
    ) -> Result<Arc<denoiser::State<R, K, T, A, V>>, Error> {
        let prepared = request::Prepared::<R, K, T, A, V>::new(
            &self.envelope,
            plan,
            positions,
            self.inputs.transformer().rope_theta(),
        )?;
        // One replicated upload supplies a view of each prompt row.
        let rows = {
            let source = HostBuffer::from(bf16::to_buf(encoded).repeat(PARTS));
            let buffer = block_on(source.to_hbm(&mut device.pdma).into_future())
                .map_err(Error::device("pipeline"))?;
            let bytes = Condition::SIZE * std::mem::size_of::<bf16>();
            (0..plan.text_tokens())
                .map(|row| {
                    buffer
                        .alias(row * bytes..(row + 1) * bytes)
                        .map_err(Error::device("pipeline"))
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        let request = block_on(request::Request::upload(prepared, device))?;
        let text = self.conditioner.prepare(device, plan, rows).await?;
        Ok(Arc::new(denoiser::State::new(request, text)?))
    }

    /// Downloads every component's weights into the host form they were placed from.
    pub(super) fn to_host(&self, device: &mut Device) -> Result<weights::Prepared, Error> {
        Ok(weights::Prepared {
            inputs: self.inputs.clone(),
            denoiser: self.denoiser.to_host(device)?,
            video: self.video.to_host(device)?,
            audio: self.audio.to_host(device)?,
            text: self.encoder.to_host(device)?,
        })
    }
}
